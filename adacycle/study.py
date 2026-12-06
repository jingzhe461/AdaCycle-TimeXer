"""Fit the predeclared fixed-parameter jobs, then freeze weights for testing."""

import argparse
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter, sleep

from .utils import sha256, write_json
from .config import defaults, MODE, SITES, HORIZONS, experiment_jobs, export_plan


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def source_files():
    root = Path(__file__).resolve().parent.parent
    files = [
        root / "run.py",
        *root.glob("requirements*.txt"),
        root / "manifest.json",
    ]
    files.extend(
        p
        for folder in (root / "adacycle", root / "scripts")
        for p in folder.rglob("*")
        if p.is_file() and p.suffix in (".py", ".sh") and "__pycache__" not in p.parts
    )
    return sorted(files)


@lru_cache(maxsize=1)
def fixed_plan():
    from .data.dataset import CLEAN

    code = Path(__file__).resolve().parent
    root = code.parent
    sources = source_files()
    inputs = sorted(
        [CLEAN / "cleaning_rules.json"]
        + [
            CLEAN / site / name
            for site in sorted({j["site"] for j in experiment_jobs()})
            for name in ("hourly.csv", "unreleased_interpolation.npz")
        ]
    )
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing prepared inputs: " + ", ".join(missing))
    return dict(
        version=1,
        mode=MODE,
        hyperparameter_search=False,
        configurations_per_model_dataset=1,
        training_jobs=len(experiment_jobs()),
        configuration_count_scope="initial presets; numerical retries are counted separately",
        numerical_retry_policy=dict(
            model="GCGNet",
            maximum_attempts=2,
            learning_rate_factors=[1.0, 0.1],
            trigger="FloatingPointError only",
        ),
        checkpoint_selection="primary and three ablations: validation peak-weighted SmoothL1 + explicit L2; five baselines: validation total-load MAE",
        ablation_policy="w/o-RCF, w/o-Cluster and StaticCycle only; selected jobs declared before training",
        jobs=[
            dict(**j, settings=defaults(j["model"], j["site"]))
            for j in experiment_jobs()
        ],
        code_sha256={str(p.relative_to(root)): sha256(p) for p in sources},
        data_sha256={str(p.relative_to(CLEAN)): sha256(p) for p in inputs},
        preset_manifest_sha256=sha256(root / "manifest.json"),
    )


def register_plan(results):

    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    path = results / "fixed_plan.json"
    plan = fixed_plan()
    if path.exists() and json.loads(path.read_text()) != plan:
        raise RuntimeError(
            "Fixed parameters, code or data changed; use a new output directory"
        )
    if not path.exists():
        write_json(path, plan)
    return plan


def check_registered_plan(results):
    path = Path(results) / "fixed_plan.json"
    if not path.exists() or json.loads(path.read_text()) != fixed_plan():
        raise RuntimeError("Missing or changed predeclared fixed plan")


def freeze_checkpoints(results, device):
    from .training import job_directory, job_configuration, completed_job

    results = Path(results)
    check_registered_plan(results)
    records = {}
    for job in experiment_jobs():
        out = job_directory(results, job)
        cfg = job_configuration(
            job["site"], job["horizon"], job["seed"], job["model"], device
        )
        if not out.is_dir() or not completed_job(out, cfg):
            raise RuntimeError(f"All training must complete before testing: {out}")
        records[str(out.relative_to(results))] = dict(
            best_sha256=sha256(out / "best.pt"),
            complete_sha256=sha256(out / "complete.json"),
            config_sha256=sha256(out / "config.json"),
        )
    payload = dict(fixed_plan_sha256=digest(fixed_plan()), checkpoints=records)
    payload["seal"] = digest(payload)
    path = results / "frozen_checkpoints.json"
    if path.exists() and json.loads(path.read_text()) != payload:
        raise RuntimeError("Previously frozen checkpoints changed")
    if not path.exists():
        write_json(path, payload)
    return payload


def verify_fixed_plan(results, job=None):
    """Testing requires the complete predeclared study to be frozen."""
    from .training import job_directory, saved_settings

    results = Path(results)
    check_registered_plan(results)
    path = results / "frozen_checkpoints.json"
    if not path.exists():
        raise RuntimeError(
            "Testing requires all planned completed, frozen training jobs"
        )
    payload = json.loads(path.read_text())
    if digest({k: v for k, v in payload.items() if k != "seal"}) != payload.get("seal"):
        raise RuntimeError("Frozen checkpoint seal mismatch")
    expected = {
        str(job_directory(results, j).relative_to(results)) for j in experiment_jobs()
    }
    if (
        payload["fixed_plan_sha256"] != digest(fixed_plan())
        or set(payload["checkpoints"]) != expected
    ):
        raise RuntimeError("Frozen study is incomplete or differs from the fixed plan")
    if job is not None:
        if job not in experiment_jobs():
            raise ValueError("Unexpected study job")
        out = job_directory(results, job)
        if saved_settings(out) != defaults(job["model"], job["site"]):
            raise RuntimeError("Job settings differ from the fixed source preset")
        record = payload["checkpoints"][str(out.relative_to(results))]
        for filename, key in (
            ("best.pt", "best_sha256"),
            ("complete.json", "complete_sha256"),
            ("config.json", "config_sha256"),
        ):
            if sha256(out / filename) != record[key]:
                raise RuntimeError(f"Frozen artifact changed: {out / filename}")
    return payload


def worker(results, site, horizon, device_name, threads):
    import torch
    from .training import configure_runtime, run
    from .data.dataset import Data

    device = configure_runtime(device_name, threads)
    check_registered_plan(results)
    grouped = Data(site, horizon, allow_test=False)
    jobs = [
        j for j in experiment_jobs() if j["site"] == site and j["horizon"] == horizon
    ]
    for job in jobs:
        started = perf_counter()
        data = (
            Data(site, horizon, grouped=False, allow_test=False)
            if job["model"] == "AdaCycle-w/o-Cluster"
            else grouped
        )
        run(site, horizon, job["seed"], job["model"], device, results, data)
        print(
            "JOB_DONE",
            json.dumps(job),
            "session_seconds",
            perf_counter() - started,
            flush=True,
        )
        del data
        if device.type == "cuda":
            torch.cuda.empty_cache()


def coordinate(results, workers, device_name, threads):

    pending = list(dict.fromkeys((j["site"], j["horizon"]) for j in experiment_jobs()))
    active = []
    logs = Path(results) / "training_logs"
    logs.mkdir(exist_ok=True)
    started = perf_counter()
    try:
        while pending or active:
            while pending and len(active) < workers:
                site, h = pending.pop(0)
                handle = (logs / f"{site}_H{h}.log").open("a")
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "adacycle.study",
                    "--output",
                    str(results),
                    "--worker",
                    site,
                    str(h),
                    "--device",
                    device_name,
                    "--threads",
                    str(threads),
                ]
                process = subprocess.Popen(
                    command,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    cwd=Path(__file__).resolve().parent.parent,
                )
                active.append((site, h, process, handle))
            for site, h, process, handle in list(active):
                if process.poll() is None:
                    continue
                active.remove((site, h, process, handle))
                handle.close()
                if process.returncode:
                    raise RuntimeError(f"Worker failed: {site}/H{h}; inspect {logs}")
            write_json(
                Path(results) / "training_status.json",
                dict(
                    state="training_fixed_presets",
                    pending_blocks=len(pending),
                    active=[
                        dict(site=s, horizon=h, pid=p.pid) for s, h, p, _ in active
                    ],
                    coordinator_wall_seconds=perf_counter() - started,
                    workers=workers,
                ),
            )
            if active:
                sleep(0.5)
    finally:
        for _, _, process, handle in active:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            handle.close()
        path = Path(results) / "coordinator_sessions.json"
        sessions = json.loads(path.read_text()) if path.exists() else []
        sessions.append(
            dict(
                wall_seconds=perf_counter() - started,
                workers=workers,
                timestamp=datetime.now(timezone.utc).isoformat(),
                timing="wall time, not exclusive GPU time",
            )
        )
        write_json(path, sessions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--worker", nargs=2, metavar=("SITE", "HORIZON"))
    args = p.parse_args()
    results = args.output.resolve()

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.worker:
        site, h = args.worker
        if site not in SITES or int(h) not in HORIZONS:
            raise ValueError("Invalid worker")
        worker(results, site, int(h), args.device, args.threads)
        return
    results.mkdir(parents=True, exist_ok=True)
    with (results / ".fixed_study.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        export_plan(results, experiment_jobs())
        register_plan(results)
        if args.plan_only:
            print(
                "FIXED_PLAN: 1 initial preset/model/dataset; GCGNet at most 1 logged numerical retry;",
                len(experiment_jobs()),
                "jobs; seeds",
                sorted({j["seed"] for j in experiment_jobs()}),
            )
            return
        coordinate(results, args.workers, args.device, args.threads)
        from .training import configure_runtime

        freeze_checkpoints(results, configure_runtime(args.device, args.threads))
        write_json(
            results / "training_status.json",
            dict(state="all_fixed_jobs_frozen", training_jobs=len(experiment_jobs())),
        )


if __name__ == "__main__":
    main()
