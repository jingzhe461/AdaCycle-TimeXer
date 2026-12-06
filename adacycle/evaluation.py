"""Evaluate frozen best checkpoints on test data; never train or select on test."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data.dataset import Data, RESULTS
from .utils import atomic_file, sha256, write_json
from .config import experiment_jobs, export_plan
from .training import (
    completed_job,
    configure_runtime,
    evaluate,
    job_configuration,
    job_directory,
    make_model,
    predict_neural,
    saved_settings,
)
from .study import verify_fixed_plan


def evaluation_fingerprint():
    # Training signatures cover the model/data/metric code. This additionally
    # pins the test-only orchestration, which was absent from those signatures.
    source = Path(__file__).resolve()
    return {
        p.name: sha256(p)
        for p in (source, source.parent / "study.py", source.parent.parent / "run.py")
    }


def test_completed(out, configuration):
    marker = out / "test_complete.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    if saved.get("evaluation_code_sha256") != evaluation_fingerprint():
        raise RuntimeError(
            f"Test evaluation source changed or was not recorded: {out}. Use a fresh output directory."
        )
    if saved.get("signature") != configuration["signature"] or saved.get(
        "best_sha256"
    ) != sha256(out / "best.pt"):
        raise RuntimeError(f"Test results do not match the frozen checkpoint: {out}")
    artifacts = saved.get("artifacts", {})
    if set(artifacts) != {"test.npz", "test_metrics.csv"}:
        raise RuntimeError(f"Incomplete test result marker: {out}")
    for name, digest in artifacts.items():
        if not (out / name).is_file() or sha256(out / name) != digest:
            raise RuntimeError(f"Test result is missing or changed: {out / name}")
    return True


def evaluate_job(job, results, device):
    verify_fixed_plan(results, job)
    out = job_directory(results, job)
    if not (out / "complete.json").exists():
        raise RuntimeError(f"Training/validation is not complete: {out}")
    with (out / ".job.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = saved_settings(out)
        configuration = job_configuration(
            job["site"], job["horizon"], job["seed"], job["model"], device, settings
        )
        if not completed_job(out, configuration):
            raise RuntimeError(f"Unverified training artifacts: {out}")
        if test_completed(out, configuration):
            print(f"Verified completed test: {out}", flush=True)
            return
        data = Data(
            job["site"], job["horizon"], grouped=job["model"] != "AdaCycle-w/o-Cluster"
        )
        model = make_model(job["model"], data, settings).to(device)
        model.evaluation_seed = job["seed"]
        model.load_state_dict(
            torch.load(out / "best.pt", map_location=device, weights_only=True)
        )
        forecast = predict_neural(model, data, "test", device)
        rows, actual = evaluate(data, forecast, "test")
        with atomic_file(out / "test.npz") as handle:
            np.savez_compressed(
                handle,
                origins=data.origins["test"].numpy(),
                actual=actual,
                forecast=forecast,
            )
        with atomic_file(out / "test_metrics.csv", "w") as handle:
            pd.DataFrame([dict(**job, split="test", **row) for row in rows]).to_csv(
                handle, index=False
            )
        write_json(
            out / "test_complete.json",
            {
                "signature": configuration["signature"],
                "best_sha256": sha256(out / "best.pt"),
                "evaluation_code_sha256": evaluation_fingerprint(),
                "artifacts": {
                    name: sha256(out / name)
                    for name in ("test.npz", "test_metrics.csv")
                },
            },
        )
        print(f"Test evaluated without training: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    plan = json.loads((args.output / "study_plan.json").read_text())
    jobs = plan["jobs"]
    # Check model/site/horizon/seed domains before using saved paths.
    for job in jobs:
        experiment_jobs([job["site"]], [job["horizon"]], [job["seed"]], [job["model"]])
    export_plan(args.output, jobs)
    device = configure_runtime(args.device, args.threads)
    for job in jobs:
        evaluate_job(job, args.output, device)
    summarize(args.output, require_complete=True, include_test=True)


def summarize(output, require_complete=True, include_test=True):
    output = Path(output)
    jobs = json.loads((output / "study_plan.json").read_text())["jobs"]
    if include_test:
        verify_fixed_plan(output)
    parts = []
    for job in jobs:
        folder = job_directory(output, job)
        config = json.loads((folder / "config.json").read_text())
        valid = completed_job(folder, config)
        if include_test:
            verify_fixed_plan(output, job)
            valid = valid and test_completed(folder, config)
        if not valid:
            if require_complete:
                raise RuntimeError(f"Missing verified completion: {folder}")
            continue
        parts.append(
            pd.read_csv(
                folder / ("test_metrics.csv" if include_test else "metrics.csv")
            )
        )
    if not parts:
        raise RuntimeError("No complete metrics")
    frame = pd.concat(parts, ignore_index=True)
    target = output / "summary"
    target.mkdir(exist_ok=True)
    name = "test" if include_test else "validation"
    frame.to_csv(target / f"{name}_metrics.csv", index=False)
    for seed, group in frame.groupby("seed", sort=False):
        group.to_csv(target / f"seed{seed}_{name}_metrics.csv", index=False)
        group.loc[group.target.eq("total")].to_csv(
            target / f"seed{seed}_{name}_total.csv", index=False
        )
    print(f"Exported {len(jobs)} jobs to {target}; seeds kept separate")
