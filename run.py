#!/usr/bin/env python3
"""Plan, train, freeze and evaluate the AdaCycle core experiments."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parent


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
