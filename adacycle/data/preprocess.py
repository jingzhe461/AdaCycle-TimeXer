"""BDG2 cleaning, training-only clustering and origin-time interpolation revisions."""

import numpy as np
from statsmodels.tsa.seasonal import STL
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from .dataset import BDG2_COUNTS, BDG2_START
from ..config import CLUSTER_SEEDS
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import sys
from .dataset import RAW
from ..utils import sha256


WINDOW = 168


STL_STEP = 1


GAP_LIMIT = 3


FREEZE_HOURS = 4


FAULT_RATE = 0.15


LOCAL_HOURS = 5


def flagged_for_removal(series, train_hours):
    """Screen whole meters using only their training interval."""
    train = series.iloc[:train_hours]
    zero = train.eq(0)
    frozen = zero & zero.groupby((~zero).cumsum()).transform("sum").ge(FREEZE_HOURS)
    return float(train.isna().mean()), float(frozen.mean())


def fill_gaps(series, train_hours, boundaries):
    """Return finalized samples, causal initial samples, and endpoint availability.

    Right endpoints are used only for bounded gaps of at most three hours.
    Fitted statistics never use a right endpoint from a later data split.
    """
    values = series.to_numpy(dtype=float, copy=True)
    missing = ~np.isfinite(values)
    if not missing.any():
        return values, values.copy(), np.full(len(values), -1, dtype=np.int32)
    hours = np.asarray(series.index.dayofweek * 24 + series.index.hour)
    training = series.iloc[:train_hours]
    typical = training.groupby(hours[:train_hours]).median()
    medians = typical.reindex(np.arange(168)).to_numpy()[hours]
    fallback = np.where(np.isfinite(medians), medians, training.median())
    if not np.isfinite(fallback).all():
        raise ValueError(f"No valid training observations for {series.name!r}")

    index = np.arange(len(values))
    left = np.maximum.accumulate(np.where(missing, -1, index))
    right = np.minimum.accumulate(np.where(missing, len(values), index)[::-1])[::-1]
    local = (
        missing & (left >= 0) & (right < len(values)) & (right - left - 1 <= GAP_LIMIT)
    )
    # Preserve closed training, validation and test labels. An endpoint in the next
    # split can never affect fitted statistics or the score used for early stopping.
    for stop in boundaries:
        local &= ~((index < stop) & (right >= stop))
    causal = np.where(missing, fallback, values)
    final = causal.copy()
    pos = np.flatnonzero(local)
    a, b = left[pos], right[pos]
    final[pos] = values[a] + (values[b] - values[a]) * (pos - a) / (b - a)
    release = np.full(len(values), -1, dtype=np.int32)
    release[pos] = b
    return final, causal, release


def available_window(final, causal, release, start, stop):
    """Use interpolation only when its right endpoint predates stop."""
    return np.where(release[start:stop] < stop, final[start:stop], causal[start:stop])


def flag_spikes(series, initial, causal, release, temperature, hot):
    """Fit a trailing 168-hour STL window ending at each observed hour.

    Compare that hour's STL residual with the earlier residuals in the
    same window. Use neither observations nor gap endpoints after that hour.
    """
    observed = series.to_numpy()
    positions = np.arange(len(series))
    grid = positions % 24
    eligible = positions[(positions >= WINDOW - 1) & np.isfinite(observed)]
    residuals = np.empty((len(eligible), WINDOW))
    for j, hour in enumerate(eligible):
        values = available_window(initial, causal, release, hour - WINDOW + 1, hour + 1)
        fit = STL(
            values,
            period=24,
            seasonal_jump=3,
            trend_jump=12,
            low_pass_jump=12,
        ).fit(inner_iter=1, outer_iter=0)
        residuals[j] = fit.resid
    prior = residuals[:, :-1]
    residual = residuals[:, -1]
    q1, q3 = np.quantile(prior, [0.25, 0.75], axis=1)
    beyond_sigma = np.abs(residual - prior.mean(1)) > 3 * prior.std(axis=1, ddof=1)
    beyond_iqr = (residual < q1 - 1.5 * (q3 - q1)) | (residual > q3 + 1.5 * (q3 - q1))
    high_temp_rise = (temperature[eligible] >= hot) & (residual > 0)
    flagged = np.zeros(len(series), dtype=bool)
    flagged[eligible] = beyond_sigma & beyond_iqr & ~high_temp_rise

    # Use only earlier, valid readings in the same civil day.
    repaired = np.full(len(series), np.nan)
    valid = observed.copy()
    valid[flagged] = np.nan
    for i in np.flatnonzero(flagged):
        nearby = valid[i - min(grid[i], LOCAL_HOURS) : i]
        usable = nearby[np.isfinite(nearby)]
        if usable.size:
            repaired[i] = np.median(usable)
    return flagged, repaired


def clean_meter(series, temperature, hot, train_hours, boundaries):
    """Invalid numbers, interpolation, STL screening and audit flags."""
    series = series.where(np.isfinite(series) & series.ge(0))
    missing, frozen = flagged_for_removal(series, train_hours)
    if missing > FAULT_RATE or frozen > FAULT_RATE:
        return None, missing, frozen
    final, initial, release = fill_gaps(series, train_hours, boundaries)
    spike, corrections = flag_spikes(series, final, initial, release, temperature, hot)

    # Remove anomalous anchors before interpolating missing meter readings.
    valid = series.mask(spike)
    final, initial, release = fill_gaps(valid, train_hours, boundaries)
    # A flagged reading with no previous valid neighbor falls back to the
    # same-clock training median rather than waiting for a future repair.
    final[spike], release[spike] = initial[spike], -1
    fix = spike & np.isfinite(corrections)
    final[fix] = initial[fix] = corrections[fix]
    flags = np.select(
        [spike, release >= 0, series.isna().to_numpy()],
        [3, 1, 2],
        default=0,
    ).astype(np.uint8)
    return (final, initial, release, flags), missing, frozen


def unresolved_delta(final, initial, release):
    """At lag 0, 1 or 2 after timestamp, how far the known value is from final."""
    wait = np.arange(len(final))[:, None] + np.arange(GAP_LIMIT)
    return np.where(wait < release[:, None], (initial - final)[:, None], 0)


TRAIN = BDG2_COUNTS[0]


GRID = pd.date_range(BDG2_START, periods=sum(BDG2_COUNTS), freq="h", name="timestamp")


def shape_features(meters, temperature):
    frame = meters.iloc[:TRAIN]
    work = frame.index.dayofweek < 5
    curve = frame[work].groupby(frame.index[work].hour).mean()
    mean = frame.mean().clip(lower=1e-8)
    profile = curve / mean
    day = frame.groupby(frame.index.normalize())
    afternoon = work & (frame.index.hour >= 13) & (frame.index.hour <= 17)
    temp = (temperature.iloc[:TRAIN][afternoon] - 20).clip(lower=0)
    slope = (
        frame.loc[afternoon].apply(lambda s: s.cov(temp)) / max(temp.var(), 1e-8) / mean
    )
    descriptors = pd.DataFrame(
        {
            "overnight": profile.loc[0:5].mean(),
            "morning": profile.loc[6:10].mean(),
            "midday": profile.loc[11:15].mean(),
            "evening": profile.loc[16:20].mean(),
            "late": profile.loc[21:23].mean(),
            "weekend_ratio": frame[~work].mean() / frame[work].mean().clip(lower=1e-8),
            "load_factor": (day.mean() / day.max().replace(0, np.nan)).mean(),
            "am_peak_hour": curve.loc[0:11].idxmax(),
            "pm_peak_hour": curve.loc[12:23].idxmax(),
            "cooling_slope": slope,
        }
    ).fillna(0)
    return descriptors, profile.T


def cluster(features, profiles, metadata):
    # Give the full 24-hour shape and the ten behavior descriptors equal weight
    # in the squared Euclidean distance, irrespective of their column counts.
    behavior = StandardScaler().fit_transform(features) / np.sqrt(features.shape[1])
    shape = StandardScaler().fit_transform(profiles.loc[features.index]) / np.sqrt(
        profiles.shape[1]
    )
    values = np.column_stack((behavior, shape))
    scores = []
    first_seed_labels = {}
    for k in range(2, 9):
        for seed in CLUSTER_SEEDS:
            model = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=seed)
            labels = model.fit_predict(values)
            scores.append((k, seed, model.inertia_, silhouette_score(values, labels)))
            if seed == CLUSTER_SEEDS[0]:
                first_seed_labels[k] = labels
    scores = pd.DataFrame(scores, columns=["K", "seed", "inertia", "silhouette"])
    selected_k = cluster_diagnostics(scores)["selected_K"]
    assignments = first_seed_labels[selected_k]
    # Map IDs using training-building metadata without constraining the unsupervised fit.
    if selected_k == 4:
        usage = metadata.loc[features.index, "primaryspaceusage"].str.lower().fillna("")
        patterns = ["office", "education", "healthcare|public", "retail|lodging"]
        votes = np.array(
            [
                [usage[assignments == i].str.contains(p).sum() for p in patterns]
                for i in range(4)
            ]
        )
        row, col = linear_sum_assignment(-votes)
        mapping = dict(zip(row, col + 1))
    else:
        mapping = {i: i + 1 for i in range(selected_k)}
    return (
        pd.Series(assignments, index=features.index, name="cluster").map(mapping),
        scores,
    )


def cluster_diagnostics(scores):
    by_k = scores.groupby("K", as_index=False)[["inertia", "silhouette"]].mean()
    k = by_k.K.to_numpy()
    inertia = by_k.inertia.to_numpy()
    curve = (inertia - inertia[-1]) / (inertia[0] - inertia[-1])
    diagonal = (k[-1] - k) / (k[-1] - k[0])
    eligible = by_k[by_k.K > 3]
    if eligible.empty:
        raise ValueError("K > 3 requires at least one candidate")
    selected = eligible.sort_values(["silhouette", "K"], ascending=[False, True]).iloc[
        0
    ]
    return {
        "selected_K": int(selected.K),
        "inertia_knee_K": int(k[np.argmax(diagonal - curve)]),
        "best_silhouette_K": int(by_k.loc[by_k.silhouette.idxmax(), "K"]),
    }


def read_table(path, columns):
    numeric = [c for c in columns if c not in ("timestamp", "site_id")]
    frame = pd.read_csv(path, usecols=columns)
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    return frame[columns]


BOUNDARIES = (TRAIN, TRAIN + BDG2_COUNTS[1])


SPLITS = ("train", "validation", "test")


def split_hours(dataset, index, counts, manifest):
    stop = 0
    for name, size in zip(SPLITS, counts):
        start, stop = stop, stop + size
        manifest.append((dataset, name, index[start], index[stop - 1], size))
    return np.repeat(SPLITS, counts)


def weather_for_site(weather, site):
    grid = pd.DataFrame({"site_id": site, "timestamp": GRID})
    station = weather[weather.site_id.eq(site)]
    aligned = grid.merge(
        station, on=["site_id", "timestamp"], how="left", validate="one_to_one"
    )
    aligned = aligned.set_index("timestamp").drop(columns="site_id")
    final, initial, release = {}, {}, {}
    for name, col in aligned.items():
        col = col.where(np.isfinite(col))
        if col.iloc[:TRAIN].notna().any():
            final[name], initial[name], release[name] = fill_gaps(
                col, TRAIN, BOUNDARIES
            )
    return pd.DataFrame(final, index=GRID), initial, release


def meter_job(payload):
    name, values, temp, hot = payload
    series = pd.Series(values, index=GRID, name=name)
    return name, *clean_meter(series, temp, hot, TRAIN, BOUNDARIES)


def station_meters(raw, initial_weather, pool):
    temp = initial_weather["airTemperature"]
    hot = np.quantile(temp[:TRAIN], 0.90)
    tasks = ((name, series.to_numpy(), temp, hot) for name, series in raw.items())
    finished = (
        map(meter_job, tasks)
        if pool is None
        else pool.map(meter_job, tasks, chunksize=4)
    )
    results, rows = {}, []
    for name, result, missing, frozen in finished:
        row = dict(
            building_id=name,
            kept=result is not None,
            train_missing=missing,
            train_frozen=frozen,
            interpolated=0,
            median_filled=0,
            repaired_spikes=0,
        )
        if result is not None:
            results[name] = result
            flags = result[-1]
            row.update(
                interpolated=int((flags == 1).sum()),
                median_filled=int((flags == 2).sum()),
                repaired_spikes=int((flags == 3).sum()),
            )
        rows.append(row)
    return results, pd.DataFrame(rows)


def aggregate(out, site, weather, weather_initial, weather_release, results, labels):
    columns = list(weather.columns)
    columns.extend(["load_kWh", "C1", "C2", "C3", "C4"])
    delta = np.zeros((len(GRID), GAP_LIMIT, len(columns)))
    for j, name in enumerate(weather.columns):
        delta[:, :, j] = unresolved_delta(
            weather[name].to_numpy(), weather_initial[name], weather_release[name]
        )
    cluster_loads = np.zeros((len(GRID), 4))
    cluster_deltas = np.zeros((len(GRID), GAP_LIMIT, 4))
    count = np.zeros(4, dtype=int)
    for meter_id, (final, causal, release, _) in results.items():
        group = int(labels.at[meter_id]) - 1
        cluster_loads[:, group] += final
        cluster_deltas[:, :, group] += unresolved_delta(final, causal, release)
        count[group] += 1
    if (count == 0).any():
        raise ValueError(f"{site} lacks at least one of the four clusters")
    loads = pd.DataFrame(cluster_loads, index=GRID, columns=["C1", "C2", "C3", "C4"])
    loads["load_kWh"] = loads.sum(axis=1)
    frame = (
        loads.reset_index()
        .assign(site_id=site)
        .merge(
            weather.reset_index().assign(site_id=site),
            on=["site_id", "timestamp"],
            how="left",
            validate="one_to_one",
        )
        .set_index("timestamp")[columns]
    )
    delta[:, :, -5] = cluster_deltas.sum(axis=2)
    delta[:, :, -4:] = cluster_deltas
    frame.to_csv(out / "hourly.csv")
    np.savez_compressed(
        out / "unreleased_interpolation.npz", columns=np.array(columns), delta=delta
    )
    pd.DataFrame({"cluster": range(1, 5), "retained_meters": count}).to_csv(
        out / "cluster_counts.csv", index=False
    )
    hours = GRID[:TRAIN]
    training = frame[["C1", "C2", "C3", "C4"]].iloc[:TRAIN]
    curves = training.groupby(hours.dayofweek * 24 + hours.hour).mean()
    curves.to_csv(out / "cluster_curves.csv")
    assert np.isfinite(frame.to_numpy()).all() and np.isfinite(delta).all()


def rebuild(output, workers=4):
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    audit = {}
    split_hours("BDG2", GRID, BDG2_COUNTS, manifest)
    meter_path = RAW / "electricity_cleaned.csv"
    with meter_path.open() as f:
        header = f.readline().strip().split(",")
    metadata = (
        pd.read_csv(RAW / "metadata.csv").set_index("building_id").loc[header[1:]]
    )
    weather_header = pd.read_csv(RAW / "weather.csv", nrows=0).columns.tolist()
    weather = read_table(RAW / "weather.csv", weather_header)
    weather["timestamp"] = pd.to_datetime(weather.timestamp)
    if weather.duplicated(["site_id", "timestamp"]).any():
        raise ValueError("Duplicated (site_id, timestamp) in weather data")
    features, profiles, details, sites = [], [], [], {}
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for site, buildings in metadata.groupby("site_id"):
            positions = ["timestamp", *buildings.index]
            raw = read_table(meter_path, positions)
            raw = raw.set_index(pd.to_datetime(raw.pop("timestamp"))).sort_index()
            # Validate local hourly timestamps without timezone conversion.
            if raw.index.tz is not None or not np.array_equal(
                raw.index.to_numpy(dtype="datetime64[ns]"),
                GRID.to_numpy(dtype="datetime64[ns]"),
            ):
                raise ValueError(
                    f"{site} electricity timestamps do not match the hourly grid"
                )
            raw = raw.apply(pd.to_numeric, errors="coerce")
            w, start_w, release_w = weather_for_site(weather, site)
            results, table = station_meters(raw, start_w, pool)
            table.insert(0, "site", site)
            details.append(table)
            if results:
                meters = pd.DataFrame(
                    {key: value[0] for key, value in results.items()}, index=GRID
                )
                descriptors, weekday_shapes = shape_features(meters, w.airTemperature)
                features.append(descriptors)
                profiles.append(weekday_shapes)
            if site in ("Fox", "Rat"):
                (output / site).mkdir()
                sites[site] = (w, start_w, release_w, results)
            print(site, f"{len(results)}/{len(raw.columns)}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    traits = pd.concat(features)
    shapes = pd.concat(profiles)
    labels, scores = cluster(traits, shapes, metadata)
    if labels.nunique() != 4:
        raise RuntimeError(
            "The constrained search selected K != 4. Update downstream group columns before rebuilding."
        )
    for site, (w, start_w, release_w, results) in sites.items():
        aggregate(output / site, site, w, start_w, release_w, results, labels)
    traits.to_csv(output / "cluster_features.csv")
    shapes.to_csv(output / "cluster_profiles.csv")
    labels.to_csv(output / "building_clusters.csv")
    scores.to_csv(output / "cluster_scores.csv", index=False)
    per_meter = pd.concat(details, ignore_index=True)
    per_meter.to_csv(output / "meter_screening.csv", index=False)
    counts = per_meter.groupby("site").agg(
        all_meters=("kept", "size"),
        kept_meters=("kept", "sum"),
        interpolated=("interpolated", "sum"),
        median_filled=("median_filled", "sum"),
        repaired_spikes=("repaired_spikes", "sum"),
    )
    counts["filled_values"] = counts.interpolated + counts.median_filled
    counts.to_csv(output / "cleaning_counts.csv")
    pd.DataFrame(
        manifest, columns=["dataset", "split", "start", "end", "hours"]
    ).to_csv(output / "splits.csv", index=False)
    audit.update(
        {
            "hourly_site_join": "one_to_one, left on site_id and timestamp",
            "reference_hours": WINDOW,
            "STL_stride_hours": STL_STEP,
            "STL_period_hours": 24,
            "IQR_factor": 1.5,
            "sigma_factor": 3,
            "maximum_interpolated_gap_hours": GAP_LIMIT,
            "fault_rate": FAULT_RATE,
            "zero_freeze_hours": FREEZE_HOURS,
            "same_day_neighbor_hours": LOCAL_HOURS,
            "endpoints_index": "zero-based hourly index; -1 means no two-sided interpolation",
            "missing_flag": {
                "0": "observed",
                "1": "linearly interpolated",
                "2": "training median",
                "3": "repaired anomaly",
            },
            "clustering": cluster_diagnostics(scores),
            "software": {
                "Python": sys.version.split()[0],
                **{
                    name: version(name)
                    for name in ("numpy", "pandas", "scikit-learn", "statsmodels")
                },
            },
            "raw_sha256": {
                name: sha256(RAW / name)
                for name in ("electricity_cleaned.csv", "metadata.csv", "weather.csv")
            },
        }
    )
    (output / "cleaning_rules.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2)
    )
    print("Built clean data at", output, flush=True)
