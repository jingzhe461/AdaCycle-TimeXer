"""Fixed experiment scope, model presets and training protocol."""

import csv
from copy import deepcopy
import json
import os
from pathlib import Path

L = 168
HORIZONS = (24, 48, 96, 168)
SEEDS = (42, 2024, 2025, 777, 1234)
CLUSTER_SEEDS = (42, 2024, 2025, 2026, 777)
SITES = ("Fox", "Rat")
PRIMARY = "AdaCycle-TimeXer"
CANDIDATES = ("DAG", "GCGNet", "CrossLinear")
BASELINES = ("CycleNet", "TimeXer", *CANDIDATES)
ABLATIONS = ("AdaCycle-w/o-RCF", "AdaCycle-w/o-Cluster", "AdaCycle-StaticCycle")
MODELS = (PRIMARY, *BASELINES, *ABLATIONS)
EPOCHS, PATIENCE = 50, 8
LR, WEIGHT_DECAY, L2, PEAK_WEIGHT = 5e-4, 1e-4, 1e-4, 0.5
BATCH_SIZES = {"Fox": 128, "Rat": 128}
D_MODEL, PATCH, HEADS, LAYERS, CONDITION_DIM = 128, 24, 8, 2, 32
DROPOUT, HUBER_BETA = 0.1, 1.0
CANDIDATE_SETTINGS = {
    "DAG": dict(
        stride=48,
        alpha=0.9,
        beta=0.1,
        use_c=True,
        use_t=True,
        use_c_exog=True,
        use_t_exog=True,
        infer_use_future=True,
    ),
    "GCGNet": dict(rank=4, use_norm=True, use_future_exog=True),
    "CrossLinear": dict(alpha=1.0, beta=1.0),
}


def selection():
    defaults = dict(
        sites=list(SITES),
        horizons=list(HORIZONS),
        seeds=list(SEEDS),
        models=list(MODELS),
    )
    override = json.loads(os.environ.get("ADACYCLE_SELECTION_JSON", "{}"))
    if not isinstance(override, dict) or set(override) - set(defaults):
        raise ValueError("Invalid experiment selection keys")
    defaults.update(override)
    for key, allowed in (
        ("sites", SITES),
        ("horizons", HORIZONS),
        ("seeds", SEEDS),
        ("models", MODELS),
    ):
        values = defaults[key]
        if (
            not isinstance(values, (list, tuple))
            or not values
            or len(set(values)) != len(values)
            or not set(values) <= set(allowed)
        ):
            raise ValueError(f"Invalid or duplicate {key}: {values}")
    return defaults


def experiment_jobs(sites=None, horizons=None, seeds=None, models=None):
    chosen = selection()
    for key, value, allowed in (
        ("sites", sites, SITES),
        ("horizons", horizons, HORIZONS),
        ("seeds", seeds, SEEDS),
        ("models", models, MODELS),
    ):
        if value is not None:
            if (
                not value
                or len(set(value)) != len(value)
                or not set(value) <= set(allowed)
            ):
                raise ValueError(f"Invalid or duplicate {key}: {value}")
            chosen[key] = value
    return [
        dict(site=site, horizon=h, seed=seed, model=model)
        for seed in chosen["seeds"]
        for h in chosen["horizons"]
        for site in chosen["sites"]
        for model in chosen["models"]
    ]


def weather_access(name):
    if name in (PRIMARY, *ABLATIONS, "DAG", "GCGNet"):
        return "historical and observed future weather/calendar"
    if name in ("TimeXer", "CrossLinear"):
        return "historical weather/calendar"
    return "historical load and cycle phase"


def experiment_protocol():
    return dict(
        version="adacycle-minimal-five-seeds-three-ablations-v3",
        sites=SITES,
        input_hours=L,
        horizons=HORIZONS,
        default_seeds=SEEDS,
        allowed_seeds=SEEDS,
        models=MODELS,
        baselines=BASELINES,
        ablations=ABLATIONS,
        selection=selection(),
        default_jobs=len(experiment_jobs()),
        weather_access={m: weather_access(m) for m in MODELS},
        future_weather="observed weather at target hours; oracle inputs, not issued forecasts",
        clustering_initialization_seeds=CLUSTER_SEEDS,
        clustering="training-only behavior/shape features; K>3 selects K=4; fixed labels across model seeds",
        data_partition=dict(Fox=[12240, 1752, 3552], Rat=[12240, 1752, 3552]),
        training=dict(
            primary_maximum_epochs=EPOCHS,
            primary_patience=PATIENCE,
            optimizer=dict(primary_and_ablations="AdamW", baselines="Adam"),
            primary_default_lr=LR,
            primary_weight_decay=WEIGHT_DECAY,
            primary_scheduler="CosineAnnealingLR",
            batch_sizes=BATCH_SIZES,
            shuffle=True,
            origin_stride_hours=1,
            selection=dict(
                primary_and_ablations="validation peak-weighted SmoothL1 + explicit L2",
                baselines="validation total-load MAE in physical units",
            ),
            primary_and_ablation_loss="peak-weighted SmoothL1 + explicit L2",
            baseline_loss={
                "CycleNet": "MSE",
                "TimeXer": "MSE",
                "CrossLinear": "MSE",
                "DAG": "MAE + beta*(temporal + channel reconstruction MAE)",
                "GCGNet": "MAE + graph alignment L1 + MoE + generator KL + graph KL",
            },
            L2=L2,
            peak_extra_weight=PEAK_WEIGHT,
            Huber_beta=HUBER_BETA,
            peak_threshold="per-target training 90th percentile",
            validation="eval/no_grad; sample-weighted including partial batch; L2 counted once",
            GCGNet_stability=dict(
                gradient_clip_norm=100.0,
                finite_norm_overflow="FP64 fallback",
                retry="FloatingPointError only; restart once from initial seed at LR/10; first completed attempt",
            ),
        ),
        network=dict(
            d_model=D_MODEL,
            patch=PATCH,
            heads=HEADS,
            layers=LAYERS,
            dropout=DROPOUT,
            condition_hidden_dim=CONDITION_DIM,
            encoder_FFN=False,
        ),
        variant_definitions={
            "AdaCycle-w/o-RCF": "remove dynamic cycle; retain residual, exogenous and cluster branches",
            "AdaCycle-w/o-Cluster": "predict total load directly; remove cluster embedding and fusion branch",
            "AdaCycle-StaticCycle": "replace dynamic cycle with learned 168-hour static vector",
        },
        evaluation="complete and freeze every selected training job before testing; no test model selection",
        seed_reporting="individual seed metrics; no automatic pooling or seed selection",
        tuning=dict(enabled=False, configurations_per_model_dataset=1),
    )


def export_plan(output, jobs):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(dict(protocol=experiment_protocol(), jobs=jobs)))
    path = output / "study_plan.json"
    if path.exists() and json.loads(path.read_text()) != payload:
        raise RuntimeError("Plan differs from this directory; choose a new --output")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    with (output / "experiment_jobs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("site", "horizon", "seed", "model"))
        writer.writeheader()
        writer.writerows(jobs)


MODE = "adacycle_minimal_five_seeds_three_ablations_v3"

# Only parameters used by these native architectures are listed. CycleNet's
# linear predictor has no hidden width; its upstream d_model default is unused.
NETWORKS = {
    "CycleNet": dict(cycle=168, model_type="linear", d_model=512, use_revin=True),
    "TimeXer": dict(
        d_model=512,
        d_ff=512,
        n_heads=8,
        e_layers=3,
        patch_len=24,
        dropout=0.1,
        use_norm=1,
    ),
    "DAG": dict(
        d_model=64,
        d_ff=128,
        n_heads=4,
        e_layers=1,
        patch_len=48,
        stride=48,
        dropout=0.0,
        alpha=0.9,
        beta=0.1,
    ),
    "GCGNet": dict(
        d_model=512, d_ff=256, n_heads=4, e_layers=1, patch_len=24, dropout=0.0, rank=4
    ),
    "CrossLinear": dict(d_model=768, d_ff=2048, patch_len=16, alpha=1.0, beta=1.0),
}

RECIPES = {
    "CycleNet": (5e-3, 64, 30, 5, "cycle_type3"),
    "TimeXer": (1e-4, 4, 10, 3, "type1"),
    "DAG": (1e-3, 64, 50, 5, "type3"),
    "GCGNet": (1e-4, 32, 50, 5, "type3"),
    "CrossLinear": (1e-3, 8, 10, 3, "type1"),
}


def defaults(name, site):
    if site not in BATCH_SIZES or name not in (PRIMARY, *ABLATIONS, *BASELINES):
        raise ValueError((name, site))
    primary = name in (PRIMARY, *ABLATIONS)
    if primary:
        lr, batch, epochs, patience, scheduler = (
            LR,
            BATCH_SIZES[site],
            EPOCHS,
            PATIENCE,
            "cosine",
        )
    else:
        lr, batch, epochs, patience, scheduler = RECIPES[name]
    settings = dict(
        training=dict(
            optimizer="AdamW" if primary else "Adam",
            learning_rate=lr,
            weight_decay=WEIGHT_DECAY if primary else 0.0,
            explicit_L2=L2 if primary else 0.0,
            epochs=epochs,
            patience=patience,
            scheduler=scheduler,
            batch_size=batch,
        ),
        network=deepcopy(NETWORKS.get(name, {})),
    )
    if name == "GCGNet":
        # Explicit stability intervention, not part of the upstream recipe.
        # Uniform across all sites/horizons; no test-set-driven selection.
        settings["training"]["gradient_clip_norm"] = 100.0
    return settings


def resolve(name, site, settings=None):
    expected = defaults(name, site)
    if settings is not None and settings != expected:
        raise ValueError(
            "Fixed-preset study forbids parameter overrides; use a separate study for changes"
        )
    # DAG and CrossLinear retain their official native padding for L=168.
    return expected
