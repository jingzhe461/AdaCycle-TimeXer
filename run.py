#!/usr/bin/env python3
"""Run forecasting experiments, data preparation and frozen-model interpretation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parent


PUBLISHED = ROOT / "results/interpretability"
CSV_FILES = (
    "decomposition.csv",
    "cycle_prototypes.csv",
    "cycle_coefficients.csv",
    "grouped_shap.csv",
    "grouped_ranking.csv",
)


def check_data(data_root):
    from adacycle.data.dataset import Data
    from adacycle.config import selection

    expected = json.loads((ROOT / "manifest.json").read_text())["inputs"]
    records = {}
    for site in selection()["sites"]:
        for name in ("hourly.csv", "unreleased_interpolation.npz"):
            rel = f"{site}/{name}"
            path = data_root / rel
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            records[rel] = dict(
                sha256=digest, matches_published_inputs=digest == expected[rel]
            )
        Data(site, selection()["horizons"][0], allow_test=False)
    rules = data_root / "cleaning_rules.json"
    digest = hashlib.sha256(rules.read_bytes()).hexdigest()
    records["cleaning_rules.json"] = dict(
        sha256=digest,
        matches_published_inputs=digest == expected["cleaning_rules.json"],
    )
    print(json.dumps(records, indent=2))
    if not all(v["matches_published_inputs"] for v in records.values()):
        raise SystemExit(
            "Input format is valid, but hashes differ from the archived experimental inputs"
        )


def core_main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Other commands: run.py explain --help; "
            "run.py prepare-data --help. "
            "Existing --stage options operate on the forecasting study."
        ),
    )
    parser.add_argument(
        "--stage",
        choices=("plan", "check-data", "train", "test", "all", "summary"),
        default="plan",
    )
    parser.add_argument("--suite", choices=("all", "comparison", "ablations"))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--sites", nargs="+")
    parser.add_argument("--horizons", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cache", choices=("gpu", "off"), default="gpu")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.output = args.output.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    # Environment is propagated to training workers; paths are never server-specific.
    os.environ["ADACYCLE_DATA_ROOT"] = str(args.data_root)
    os.environ["ADACYCLE_OUTPUT"] = str(args.output)
    os.environ["ADACYCLE_CACHE"] = args.cache
    os.environ.pop("ADACYCLE_SELECTION_JSON", None)
    from adacycle.config import (
        PRIMARY,
        BASELINES,
        ABLATIONS,
        selection,
        experiment_jobs,
        experiment_protocol,
    )

    chosen = selection()
    saved = args.output / "study_plan.json"
    explicit = args.suite is not None or any(
        getattr(args, k) is not None for k in chosen
    )
    if saved.exists() and not explicit:
        chosen = json.loads(saved.read_text())["protocol"]["selection"]
    if args.suite == "comparison":
        chosen["models"] = [PRIMARY, *BASELINES]
    elif args.suite == "ablations":
        chosen["models"] = list(ABLATIONS)
    for key in chosen:
        value = getattr(args, key)
        if value is not None:
            if (
                key == "models"
                and args.suite in ("comparison", "ablations")
                and not set(value) <= set(chosen[key])
            ):
                parser.error("--models must belong to the selected --suite")
            chosen[key] = value
    os.environ["ADACYCLE_SELECTION_JSON"] = json.dumps(chosen)
    try:
        jobs = experiment_jobs()
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.stage == "plan":
        print(
            json.dumps(
                dict(
                    protocol=experiment_protocol(),
                    jobs=len(jobs),
                    comparisons=sum(j["model"] in (PRIMARY, *BASELINES) for j in jobs),
                    ablations=sum(j["model"] in ABLATIONS for j in jobs),
                ),
                indent=2,
            )
        )
        return
    if args.stage == "check-data":
        check_data(args.data_root)
        return
    if args.stage == "summary":
        from adacycle.evaluation import summarize

        summarize(args.output, require_complete=True, include_test=True)
        return

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.stage in ("train", "all"):
        from adacycle.study import main as train_main

        sys.argv = [
            "adacycle.study",
            "--output",
            str(args.output),
            "--device",
            args.device,
            "--workers",
            str(args.workers),
            "--threads",
            str(args.threads),
        ]
        train_main()
    if args.stage in ("test", "all"):
        from adacycle.evaluation import main as test_main

        sys.argv = [
            "adacycle.evaluation",
            "--output",
            str(args.output),
            "--device",
            args.device,
            "--threads",
            str(args.threads),
        ]
        test_main()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def verify_processed(data_root, manifest):
    for name, expected in manifest["processed_input_sha256"].items():
        if sha256(data_root / name) != expected:
            raise ValueError(
                f"Processed input differs from the completed experiment: {name}"
            )


def verify_job_files(xai_root, job, manifest):
    relative = Path(job["site"]) / f"H{job['horizon']}" / f"seed{job['seed']}"
    folder = xai_root / relative
    marker = folder / "complete.json"
    if marker.exists():
        record = json.loads(marker.read_text())
        if record["checkpoint_sha256"] != job["checkpoint_sha256"]:
            raise ValueError("Recomputed results use a different checkpoint")
        if record["processed_input_sha256"] != manifest["processed_input_sha256"]:
            raise ValueError("Recomputed results use different processed inputs")
        if record["job"] != {k: job[k] for k in ("site", "horizon", "seed")}:
            raise ValueError(
                "Recomputed result identity does not match the requested job"
            )
        if record["method_profile"] != dict(
            samples=12, permutations=16, batch_size=32, shap_seed=42
        ):
            raise ValueError("Recomputed results do not use the paper profile")
        expected = record["files"]
        if not set(CSV_FILES).issubset(expected):
            raise ValueError("Recomputed result manifest is incomplete")
        for name, digest in expected.items():
            path = (folder / name).resolve()
            if not path.is_relative_to(folder.resolve()) or sha256(path) != digest:
                raise ValueError(f"Changed or invalid recomputed artifact: {name}")
    else:
        for name in CSV_FILES:
            rel = (relative / name).as_posix()
            if rel not in manifest["files"]:
                raise ValueError(
                    "Only the paper case is bundled. Supply this job's recomputed XAI root."
                )
            if sha256(folder / name) != manifest["files"][rel]["sha256"]:
                raise ValueError(f"Published explanation artifact changed: {rel}")
    return folder


def explain_main(argv=None):
    parser = argparse.ArgumentParser(
        prog="run.py explain",
        description="Verify or recompute the frozen-model interpretation used in Figure 7.",
    )
    parser.add_argument(
        "--stage", choices=("verify", "plan", "compute"), default="verify"
    )
    parser.add_argument("--site", choices=("Fox", "Rat"), default="Fox")
    parser.add_argument("--horizon", choices=(24, 48, 96, 168), type=int, default=24)
    parser.add_argument(
        "--seed", choices=(42, 2024, 2025, 777, 1234), type=int, default=42
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--xai-root", type=Path, default=PUBLISHED)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/interpretability"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    for name in ("data_root", "xai_root", "output"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    manifest = json.loads((PUBLISHED / "manifest.json").read_text())
    if args.stage == "plan":
        print(
            json.dumps(
                {
                    "jobs": len(manifest["completed_jobs"]),
                    "selection": manifest["completed_jobs"],
                    "bundled_paper_case": manifest["paper_case"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    job = next(
        item
        for item in manifest["completed_jobs"]
        if (item["site"], item["horizon"], item["seed"])
        == (args.site, args.horizon, args.seed)
    )
    verify_processed(args.data_root, manifest)
    if args.stage == "verify":
        folder = verify_job_files(args.xai_root, job, manifest)
        checkpoint = folder / "best.pt"
        checkpoint_key = (
            Path(args.site) / f"H{args.horizon}" / f"seed{args.seed}" / "best.pt"
        ).as_posix()
        if (
            not (folder / "complete.json").exists()
            and checkpoint_key in manifest["files"]
            and not checkpoint.is_file()
        ):
            raise FileNotFoundError("The bundled paper checkpoint is missing")
        if checkpoint.exists() and sha256(checkpoint) != job["checkpoint_sha256"]:
            raise ValueError("Bundled checkpoint changed")
        print(
            json.dumps(
                {
                    "passed": True,
                    "site": args.site,
                    "horizon": args.horizon,
                    "seed": args.seed,
                    "processed_inputs": 5,
                    "explanation_csv_files": 5,
                    "bundled_checkpoint_verified": checkpoint.exists(),
                },
                indent=2,
            )
        )
        return

    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = (
            PUBLISHED / args.site / f"H{args.horizon}" / f"seed{args.seed}" / "best.pt"
        )
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(
            "Supply --checkpoint for this job; only the paper checkpoint is bundled."
        )
    if sha256(checkpoint) != job["checkpoint_sha256"]:
        raise ValueError(
            "Checkpoint hash does not match the original frozen and tested experiment"
        )
    output = args.output / args.site / f"H{args.horizon}" / f"seed{args.seed}"
    if output.exists():
        raise FileExistsError(
            f"Use a new output directory; existing results are preserved: {output}"
        )
    if output.is_relative_to(PUBLISHED) or output.is_relative_to(args.data_root):
        raise ValueError(
            "Recomputation output must be outside published results and processed inputs"
        )
    os.environ["ADACYCLE_DATA_ROOT"] = str(args.data_root)
    import torch
    from adacycle.data.dataset import Data
    from adacycle.training import configure_runtime, make_model
    from adacycle.interpretability import decomposition_tables, grouped_shap_tables

    device = configure_runtime(args.device, args.threads)
    data = Data(args.site, args.horizon)
    model = make_model("AdaCycle-TimeXer", data).eval()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    # The original worker computed the intrinsic decomposition on CPU, then SHAP
    # on its configured device. Preserve that sequence for the numerical path.
    intrinsic = decomposition_tables(model, data)
    profile = dict(samples=12, permutations=16, batch_size=32, shap_seed=42)
    grouped = grouped_shap_tables(model, data, device=device, **profile)
    if sha256(checkpoint) != job["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint changed while explaining")
    output.mkdir(parents=True, exist_ok=False)
    intrinsic["decomposition"].to_csv(output / "decomposition.csv")
    for name in ("cycle_prototypes", "cycle_coefficients"):
        intrinsic[name].to_csv(output / f"{name}.csv", index=False)
    for name in ("grouped_shap", "grouped_ranking"):
        grouped[name].to_csv(output / f"{name}.csv", index=False)
    write_json(
        output / "numerical_checks.json",
        {"window": intrinsic["window"], "grouped": grouped["checks"]},
    )
    files = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    write_json(
        output / "complete.json",
        {
            "job": {k: job[k] for k in ("site", "horizon", "seed")},
            "checkpoint_sha256": job["checkpoint_sha256"],
            "processed_input_sha256": manifest["processed_input_sha256"],
            "method_profile": profile,
            "device": str(device),
            "torch_version": torch.__version__,
            "files": files,
            "training_performed": False,
            "published_results_overwritten": False,
        },
    )
    print(
        json.dumps(
            {"recomputed": True, "output": str(output), "device": str(device)}, indent=2
        )
    )


def prepare_data_main(argv=None):
    parser = argparse.ArgumentParser(
        prog="run.py prepare-data",
        description="Rebuild BDG2 cleaning, clustering and origin-safe interpolation revisions.",
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    raw = args.raw_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    required = ["electricity_cleaned.csv", "metadata.csv", "weather.csv"]
    missing = [n for n in required if not (raw / n).is_file()]
    if missing:
        parser.error(f"Missing raw files: {missing}")
    if output.exists():
        parser.error("--output must be a new directory; existing inputs are preserved")
    os.environ["ADACYCLE_RAW_ROOT"] = str(raw)
    sys.path.insert(0, str(ROOT))
    from adacycle.data.preprocess import rebuild

    rebuild(output, workers=args.workers)


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "explain":
        return explain_main(argv[1:])
    if argv and argv[0] == "prepare-data":
        return prepare_data_main(argv[1:])
    return core_main(argv)


if __name__ == "__main__":
    main()
