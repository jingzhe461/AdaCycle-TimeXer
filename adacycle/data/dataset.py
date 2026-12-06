"""Construct origin-safe inputs using training-only preprocessing statistics."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import torch
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.preprocessing import StandardScaler
from ..config import HORIZONS, L, SITES

ROOT = Path(__file__).resolve().parents[2]
RAW = (
    Path(os.environ.get("ADACYCLE_RAW_ROOT", ROOT / "data" / "raw"))
    .expanduser()
    .resolve()
)
CLEAN = (
    Path(os.environ.get("ADACYCLE_DATA_ROOT", ROOT / "data" / "processed"))
    .expanduser()
    .resolve()
)
RESULTS = (
    Path(os.environ.get("ADACYCLE_OUTPUT", ROOT / "outputs")).expanduser().resolve()
)
BDG2_START = "2016-01-01 00:00"
BDG2_COUNTS = (12240, 1752, 3552)
TERMS = {
    "Fox": [
        ("2016-01-11", "2016-04-29"),
        ("2016-08-18", "2016-12-02"),
        ("2017-01-09", "2017-04-28"),
        ("2017-08-17", "2017-12-01"),
    ],
    "Rat": [
        ("2016-01-04", "2016-06-17"),
        ("2016-08-22", "2016-12-21"),
        ("2017-01-03", "2017-06-14"),
        ("2017-08-21", "2017-12-21"),
    ],
}


def tensor(values):
    return torch.as_tensor(np.array(values, dtype=np.float32, copy=True))


def read_site(site, clean_root=None):
    clean_root = CLEAN if clean_root is None else Path(clean_root)
    if site not in SITES:
        raise ValueError(f"Unknown site: {site}")
    frame = pd.read_csv(
        clean_root / site / "hourly.csv", index_col="timestamp", parse_dates=True
    )
    start, counts = (BDG2_START, BDG2_COUNTS)
    required = {
        "C1",
        "C2",
        "C3",
        "C4",
        "load_kWh",
        "airTemperature",
        "dewTemperature",
        "windSpeed",
        "cloudCoverage",
        "seaLvlPressure",
    }
    if not frame.index.equals(pd.date_range(start, periods=sum(counts), freq="h")):
        raise ValueError(f"{site} does not match the required hourly timeline")
    if not required <= set(frame.columns):
        raise ValueError(
            f"{site} is missing required input columns: {sorted(required - set(frame.columns))}"
        )
    if not np.isfinite(frame[list(required)].to_numpy(dtype=float)).all():
        raise ValueError(f"{site} contains non-finite inputs or targets")
    targets = ["C1", "C2", "C3", "C4", "load_kWh"]
    if (frame[targets].to_numpy() < 0).any():
        raise ValueError(f"{site} contains negative load")
    if not np.allclose(
        frame[["C1", "C2", "C3", "C4"]].sum(axis=1),
        frame.load_kWh,
        rtol=1e-10,
        atol=1e-06,
    ):
        raise ValueError(f"{site} cluster sum differs from total load")
    return (frame, counts)


def calendars(frame, site):
    time = frame.index
    dates = time.normalize()
    holidays = USFederalHolidayCalendar().holidays(
        dates.min() - pd.Timedelta(days=1), dates.max() + pd.Timedelta(days=1)
    )
    in_term = np.zeros(len(time), dtype=bool)
    for start, end in TERMS[site]:
        in_term |= (dates >= start) & (dates <= end)
    school_break = ~in_term
    day = pd.Timedelta(days=1)
    holiday = dates.isin(holidays)
    transition = ~holiday & (
        (dates - day).isin(holidays) | (dates + day).isin(holidays)
    )
    return pd.DataFrame(
        {
            "hour_sin": np.sin(time.hour * np.pi / 12),
            "hour_cos": np.cos(time.hour * np.pi / 12),
            "weekday_sin": np.sin(time.dayofweek * 2 * np.pi / 7),
            "weekday_cos": np.cos(time.dayofweek * 2 * np.pi / 7),
            "weekend": time.dayofweek >= 5,
            "month_sin": np.sin((time.month - 1) * np.pi / 6),
            "month_cos": np.cos((time.month - 1) * np.pi / 6),
            "holiday": holiday,
            "pre_post_holiday": transition,
            "is_school": school_break,
        },
        index=time,
    ).astype(np.float32)


def thermal_features(temperature, ema):
    return torch.cat(
        (temperature, (temperature - 20).relu(), (16 - temperature).relu(), ema), dim=-1
    )


class Data:
    def __init__(
        self, site, horizon, grouped=True, *, clean_root=None, allow_test=True
    ):
        self.allow_test = allow_test
        if horizon not in HORIZONS:
            raise ValueError(f"Unsupported horizon: {horizon}")
        self.site = site
        self.horizon = horizon
        frame, (train, val, test) = read_site(site, clean_root)
        self.index = frame.index
        self.train_end = train
        self.val_end = train + val
        self.calendar = calendars(frame, site)
        calendar = self.calendar.to_numpy(copy=True)
        cyclic = [0, 1, 2, 3, 5, 6]
        self.calendar_scaler = StandardScaler().fit(calendar[:train, cyclic])
        calendar[:, cyclic] = self.calendar_scaler.transform(calendar[:, cyclic])
        self.cal = tensor(calendar)
        self.hour = torch.tensor(self.index.hour.to_numpy().copy(), dtype=torch.long)
        self.phase = self.hour + 24 * torch.tensor(
            self.index.dayofweek.to_numpy().copy()
        )
        targets = [f"C{i}" for i in range(1, 5)] if grouped else ["load_kWh"]
        columns = [
            "airTemperature",
            "dewTemperature",
            "windSpeed",
            "cloudCoverage",
            "seaLvlPressure",
        ]
        temp = ["airTemperature"]
        self.target_names = targets
        self.actual = frame[targets].to_numpy()
        self.total_sd = float(
            StandardScaler()
            .fit(self.actual[:train].sum(axis=1, keepdims=True))
            .scale_[0]
        )
        self.groups = len(targets)
        self.target_scaler = StandardScaler().fit(self.actual[:train])
        self.mean = tensor(self.target_scaler.mean_)
        self.sd = tensor(self.target_scaler.scale_)
        self.y = tensor(self.target_scaler.transform(self.actual))
        self.peak = torch.quantile(self.y[:train], 0.9, dim=0)
        self.weather_names = columns
        weather_scaler = StandardScaler().fit(frame[columns].iloc[:train])
        self.weather = tensor(weather_scaler.transform(frame[columns]))
        self.weather_mean = tensor(weather_scaler.mean_)
        self.weather_sd = tensor(weather_scaler.scale_)
        self.temperature_names = temp
        self.temp = tensor(frame[temp])
        self.ema = tensor(frame[temp].ewm(span=6, adjust=False).mean())
        self.thermal = thermal_features(self.temp, self.ema)
        thermal_scaler = StandardScaler().fit(self.thermal[:train])
        self.thermal_mean = tensor(thermal_scaler.mean_)
        self.thermal_sd = tensor(thermal_scaler.scale_)
        self.origins = {
            "train": torch.arange(L, train - horizon + 1),
            "validation": torch.arange(train, train + val - horizon + 1),
            "test": torch.arange(train + val, train + val + test - horizon + 1),
        }
        values = pd.DataFrame(self.actual, index=self.index)
        w = values.rolling(L, min_periods=24)
        d = values.rolling(24, min_periods=24)
        lag = values.shift(24)
        rel = (values - lag).div(lag.where(lag != 0)).fillna(0)
        stats = np.stack((w.mean(), w.std(ddof=0), d.max() - d.min(), rel), axis=-1)
        history_scalers = [
            StandardScaler().fit(stats[L - 1 : train, g]) for g in range(self.groups)
        ]
        self.history = tensor(
            np.stack(
                [
                    scaler.transform(stats[:, g])
                    for g, scaler in enumerate(history_scalers)
                ],
                axis=1,
            )
        )
        self.history_mean = tensor(np.stack([s.mean_ for s in history_scalers]))
        self.history_sd = tensor(np.stack([s.scale_ for s in history_scalers]))
        self.load_revision, self.weather_revision = (None, None)
        base = CLEAN if clean_root is None else Path(clean_root)
        with np.load(base / site / "unreleased_interpolation.npz") as archive:
            keys = list(archive["columns"])
            delta = archive["delta"]
            if (
                len(keys) != len(set(keys))
                or not set(targets + columns) <= set(keys)
                or delta.shape != (len(frame), 3, len(keys))
                or (not np.isfinite(delta).all())
            ):
                raise ValueError(
                    f"Invalid origin-time interpolation revisions for {site}"
                )
            self.load_revision = tensor(delta[:, :, [keys.index(c) for c in targets]])
            self.weather_revision = tensor(
                delta[:, :, [keys.index(c) for c in columns]]
            )
        self.past_offsets = torch.arange(-L, 0)
        self.future_offsets = torch.arange(horizon)
        ef = 5 / 7
        self.ema_powers = torch.pow(ef, self.future_offsets + 1)
        lag = self.future_offsets[:, None] - self.future_offsets
        self.ema_kernel = torch.where(
            lag >= 0, (1 - ef) * torch.pow(ef, lag.clamp_min(0)), 0.0
        )
        assert torch.isfinite(self.y).all() and torch.isfinite(self.weather).all()
        assert torch.isfinite(self.history[L - 1 :]).all()

    def batch(self, origins, group):
        if not self.allow_test and bool(
            torch.any(origins + self.horizon > self.val_end)
        ):
            raise RuntimeError(
                "Test windows are inaccessible during training/validation"
            )
        past = origins[:, None] + self.past_offsets
        future = origins[:, None] + self.future_offsets
        idx = torch.cat((past, future), dim=1)
        load = self.y[past, group[:, None]]
        weather = self.weather[idx]
        thermal = self.thermal[past]
        history = self.history[origins - 1, group]
        temp = self.temp[future]
        initial = self.ema[origins - 1, None]
        if self.load_revision is not None:
            load, weather, thermal, history, temp, initial = self.as_of(
                origins, group, past, load, weather, thermal, history, temp, initial
            )
        ema = initial * self.ema_powers[None, :, None] + self.ema_kernel @ temp
        th = torch.cat((thermal, thermal_features(temp, ema)), dim=1)
        batch = (
            load,
            weather,
            self.cal[idx],
            (th - self.thermal_mean) / self.thermal_sd,
            history,
            self.hour[idx],
            self.phase[idx],
            group,
        )
        return (batch, self.y[future, group[:, None]])

    def as_of(self, origins, group, past, load, weather, thermal, history, temp, ema):
        """Restore revisions that were not yet released at this forecast origin.

        An interpolated point can wait at most three hours for its right endpoint,
        so only the last three observed positions of a window may be unsettled.
        """
        tail = past[:, -3:]
        age = torch.arange(2, -1, -1)
        load_delta = self.load_revision[tail, age, group[:, None]]
        weather_delta = self.weather_revision[tail, age, :]
        load[:, -3:] += load_delta / self.sd[group, None]
        weather[:, L - 3 : L] += weather_delta / self.weather_sd
        original = load * self.sd[group, None] + self.mean[group, None]
        prev = original[:, -25]
        change = torch.where(prev != 0, (original[:, -1] - prev) / prev, 0.0)
        recent = original[:, -24:]
        stats = torch.stack(
            (
                original.mean(1),
                original.std(1, unbiased=False),
                recent.amax(1) - recent.amin(1),
                change,
            ),
            dim=-1,
        )
        history = (stats - self.history_mean[group]) / self.history_sd[group]
        temp_delta = weather_delta[:, :, :1]
        lag = torch.arange(3)[:, None] - torch.arange(3)
        kernel = torch.where(lag >= 0, 2 / 7 * torch.pow(5 / 7, lag.clamp_min(0)), 0.0)
        ema_delta = kernel @ temp_delta
        thermal[:, -3:] = thermal_features(
            self.temp[tail] + temp_delta, self.ema[tail] + ema_delta
        )
        ema = ema + ema_delta[:, -1:]
        return (load, weather, thermal, history, temp, ema)

    def pairs(self, split):
        if split == "test" and (not self.allow_test):
            raise RuntimeError(
                "Test windows are inaccessible during training/validation"
            )
        o = self.origins[split]
        return (
            o.repeat_interleave(self.groups),
            torch.arange(self.groups).repeat(len(o)),
        )
