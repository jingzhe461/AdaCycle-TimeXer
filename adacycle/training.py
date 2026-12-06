"""Train the six-model and ablation study with atomic outputs and epoch-level resumption."""

from contextlib import nullcontext
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import smooth_l1_loss
from .utils import batches, check_finite
from .models.baselines import Baseline, CandidateBaseline
from .data.dataset import CLEAN, Data, RESULTS
from .models.adacycle import AdaCycle
from .config import resolve
from .utils import sha256, atomic_file, write_json
from .config import (
    ABLATIONS,
    PEAK_WEIGHT,
    PRIMARY,
    HUBER_BETA,
    experiment_protocol,
    CANDIDATES,
)


def job_configuration(site, horizon, seed, name, device, settings=None):
    code = Path(__file__).resolve().parent
    from .study import source_files

    sources = source_files()
    settings = resolve(name, site, settings)
    inputs = [CLEAN / "cleaning_rules.json"]
    inputs.extend(
        [CLEAN / site / "hourly.csv", CLEAN / site / "unreleased_interpolation.npz"]
    )
    value = {
        "job": dict(site=site, horizon=horizon, seed=seed, model=name),
        "protocol": experiment_protocol(),
        "settings": settings,
        "effective_training": dict(
            **settings["training"],
            batch_size_units="multichannel origins"
            if name == "CycleNet"
            else "target windows",
            objective=experiment_protocol()["training"]["primary_and_ablation_loss"]
            if name in (PRIMARY, *ABLATIONS)
            else experiment_protocol()["training"]["baseline_loss"][name],
            evaluation_seed=seed if name == "GCGNet" else None,
        ),
        "code_sha256": {str(p.relative_to(code.parent)): sha256(p) for p in sources},
        "data_sha256": {str(p.relative_to(CLEAN)): sha256(p) for p in inputs},
        "runtime": {
            "python": sys.version.split()[0],
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
            "threads": torch.get_num_threads(),
            "window_cache": os.environ.get("ADACYCLE_CACHE", "gpu"),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_attention_backend": "math" if device.type == "cuda" else None,
            **{
                name: version(name)
                for name in ("numpy", "pandas", "torch", "scikit-learn")
            },
        },
    }
    if name == "GCGNet":
        value["training_recipe_record"] = {
            "initial_recipe": "settings and effective_training",
            "actual_recipe": "actual_training.json and training_summary.json",
            "retry_policy": "One restart from the initial seed at initial LR / 10 after FloatingPointError only",
        }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return dict(signature=hashlib.sha256(encoded).hexdigest(), **json.loads(encoded))


def completed_job(out, configuration):
    config_file = out / "config.json"
    if config_file.exists():
        prior = json.loads(config_file.read_text())
        if prior != configuration:
            raise RuntimeError(
                f"Code, data or settings changed for {out}. Use a new --output directory."
            )
    elif any(out.iterdir()):
        existing = [p for p in out.iterdir() if p.name != ".job.lock"]
        if existing:
            raise RuntimeError(
                f"Unversioned outputs already exist in {out}. Use a new --output directory."
            )
    marker = out / "complete.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    if saved.get("signature") != configuration["signature"]:
        raise RuntimeError(f"Completion signature mismatch in {out}")
    artifacts = saved.get("artifacts", {})
    required = {
        "config.json",
        "metrics.csv",
        "validation.npz",
        "preprocessing.npz",
        "training_summary.json",
        "best.pt",
        "last.pt",
        "training.csv",
    }
    if not required <= set(artifacts):
        raise RuntimeError(f"Incomplete completion marker in {out}")
    for name, digest in artifacts.items():
        path = out / name
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f"Completed artifact is missing or changed: {path}")
    return True


def save_preprocessing(data, out):
    """Store fitted statistics needed to reproduce model inputs and units."""
    values = {
        "target_names": np.array(data.target_names),
        "weather_names": np.array(data.weather_names),
        "target_mean": data.mean.numpy(),
        "target_scale": data.sd.numpy(),
        "thermal_mean": data.thermal_mean.numpy(),
        "thermal_scale": data.thermal_sd.numpy(),
        "weather_mean": data.weather_mean.numpy(),
        "weather_scale": data.weather_sd.numpy(),
        "history_mean": data.history_mean.numpy(),
        "history_scale": data.history_sd.numpy(),
        "peak_threshold_standardized": data.peak.numpy(),
    }
    continuous = np.array([0, 1, 2, 3, 5, 6])
    fitted = data.calendar_scaler
    values.update(
        calendar_columns=continuous,
        calendar_mean=fitted.mean_,
        calendar_scale=fitted.scale_,
    )
    with atomic_file(out / "preprocessing.npz") as handle:
        np.savez_compressed(handle, **values)


def measures(actual, pred, peak, train_scale):
    error = pred.astype(np.float64) - actual
    absolute = np.abs(error)
    valid = actual != 0
    high = actual >= peak
    mae = float(absolute.mean())
    rmse = float(np.sqrt((error**2).mean()))
    extent = np.ptp(actual)
    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAE_standardized": mae / train_scale,
        "RMSE_standardized": rmse / train_scale,
        "MAPE": float((absolute[valid] / np.abs(actual[valid])).mean() * 100)
        if valid.any()
        else None,
        "NMAE": float(mae / extent) if extent > 0 else None,
        "Peak_MAE": float(absolute[high].mean()) if high.any() else None,
    }


def peak_loss(prediction, target, threshold, model):
    weights = 1 + PEAK_WEIGHT * (target >= threshold)
    point_loss = smooth_l1_loss(prediction, target, reduction="none", beta=HUBER_BETA)
    return (point_loss * weights).mean() + model.explicit_l2 * sum(
        (p.square().sum() for p in model.parameters())
    )


def predict_neural(model, data, split, device):
    stochastic = getattr(model, "stochastic_evaluation", False)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    context = torch.random.fork_rng(devices=devices) if stochastic else nullcontext()
    with context:
        if stochastic:
            torch.random.default_generator.manual_seed(model.evaluation_seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(model.evaluation_seed)
        return _predict_neural(model, data, split, device)


def _predict_neural(model, data, split, device):
    model.eval()
    forecast = []
    with torch.no_grad():
        for batch, _ in batches(data, split, 128 * data.groups, device):
            forecast.append(model(batch))
        pred = torch.cat(forecast).cpu()
        _, groups = data.pairs(split)
        pred = pred * data.sd[groups, None] + data.mean[groups, None]
    return pred.reshape(-1, data.groups, data.horizon).numpy()


def loss_for_batch(model, inputs, target, name, peak):
    if name in CANDIDATES:
        return model.training_objective(inputs, target)
    prediction = model(inputs)
    if name in (PRIMARY, *ABLATIONS):
        loss = peak_loss(prediction, target, peak[inputs[-1], None], model)
        regularization = model.explicit_l2 * sum(
            (p.square().sum() for p in model.parameters())
        )
    else:
        loss = torch.nn.functional.mse_loss(prediction, target)
        regularization = loss.new_zeros(())
    return (
        prediction,
        loss,
        {
            "forecast": loss - regularization,
            "auxiliary": loss.new_zeros(()),
            "explicit_regularization": regularization,
        },
    )


def evaluate(data, forecast, split):
    origins = data.origins[split].numpy()
    idx = origins[:, None] + np.arange(data.horizon)
    actual = data.actual[idx].transpose(0, 2, 1)
    if forecast.shape != actual.shape or not np.isfinite(forecast).all():
        raise ValueError(
            f"Invalid {split} forecast array for {data.site}: {forecast.shape}"
        )
    counts = dict(
        predictions=int(len(origins) * data.horizon),
        count_origins=len(origins),
        unique_target_hours=len(np.unique(idx)),
    )
    rows = []
    for name, y, pred, series, scale in zip(
        data.target_names,
        actual.transpose(1, 0, 2),
        forecast.transpose(1, 0, 2),
        data.actual.T,
        data.sd.numpy(),
    ):
        scored = (
            series[data.val_end :]
            if split == "test"
            else series[data.train_end : data.val_end]
        )
        rows.append(
            dict(
                target=name,
                **counts,
                **measures(y, pred, np.quantile(scored, 0.9), float(scale)),
            )
        )
    total = data.actual.sum(1)
    scored = (
        total[data.val_end :]
        if split == "test"
        else total[data.train_end : data.val_end]
    )
    rows.append(
        dict(
            target="total",
            **counts,
            **measures(
                actual.sum(1), forecast.sum(1), np.quantile(scored, 0.9), data.total_sd
            ),
        )
    )
    return (rows, actual)


def validation_primary_objective(model, data, device):
    """Evaluate the primary training objective on validation, without fitting.

    Use training-derived peak thresholds and retain the explicit L2 term.
    This function is never used by the five baselines or on test windows.
    """
    modes = [(module, module.training) for module in model.modules()]
    state = rng_state()
    totals = {
        key: torch.zeros((), device=device, dtype=torch.float64)
        for key in ("objective", "forecast", "auxiliary", "explicit_regularization")
    }
    samples = 0
    try:
        model.eval()
        with torch.no_grad():
            peak = data.peak.to(device)
            for inputs, target in batches(
                data, "validation", 128 * data.groups, device
            ):
                _, loss, parts = loss_for_batch(model, inputs, target, PRIMARY, peak)
                if not all(
                    (
                        bool(torch.isfinite(value).all())
                        for value in (loss, *parts.values())
                    )
                ):
                    raise FloatingPointError("Non-finite primary validation objective")
                n = len(target)
                totals["objective"] += loss.double() * n
                for key, value in parts.items():
                    totals[key] += value.double() * n
                samples += n
        if not samples:
            raise ValueError("Empty validation split")
        return dict(
            samples=samples,
            **{key: value.item() / samples for key, value in totals.items()},
        )
    finally:
        for module, training in modes:
            module.training = training
        restore_rng(state)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_training_log(out, logs):
    with atomic_file(out / "training.csv", "w") as handle:
        pd.DataFrame(logs).to_csv(handle, index=False)


def clip_training_gradients(model):
    """Preserve native clipping; use FP64 only when finite gradients overflow its norm.

    The native error occurs before any gradient is changed. A finite FP64
    norm permits the SAME max_norm/(norm+1e-6) scaling, evaluated in FP64 so
    neither norm accumulation nor the scaling factor overflows/underflows.
    Actual NaN/Inf gradients still fail. This is not an extra regularizer.
    """
    limit = model.experiment_settings["training"].get("gradient_clip_norm")
    if limit is None:
        return None
    parameters = list(model.parameters())
    try:
        return torch.nn.utils.clip_grad_norm_(
            parameters, max_norm=limit, error_if_nonfinite=True
        )
    except RuntimeError as error:
        if "total norm of order" not in str(error) or "non-finite" not in str(error):
            raise
        with torch.no_grad():
            gradients = [p.grad for p in parameters if p.grad is not None]
            norms = [torch.linalg.vector_norm(g.to(torch.float64)) for g in gradients]
            total = torch.linalg.vector_norm(torch.stack(norms))
            if not bool(torch.isfinite(total)):
                raise FloatingPointError(
                    "Non-finite gradients remain non-finite in FP64; refusing clipping"
                ) from error
            factor = torch.clamp(limit / (total + 1e-06), max=1.0)
            for grad in gradients:
                grad.copy_((grad.to(torch.float64) * factor).to(grad.dtype))
            print(
                f"GRADIENT_NORM_FP64_FALLBACK norm={total.item():.9e} max_norm={limit}",
                flush=True,
            )
            return total


FIT_FILES = ("last.pt", "training.csv", "best.pt", "training_summary.json")


def fit(model, data, name, out, device, signature=None):
    if name != "GCGNet":
        return _fit_once(model, data, name, out, device, signature)
    initial = json.loads(json.dumps(model.experiment_settings))
    rates = [
        initial["training"]["learning_rate"],
        initial["training"]["learning_rate"] / 10.0,
    ]
    initial_weights = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    initial_rng = rng_state()
    path = out / "numerical_retry.json"
    if path.exists():
        journal = json.loads(path.read_text())
        if journal["signature"] != signature or journal["learning_rates"] != rates:
            raise RuntimeError("Numerical retry contract changed")
    else:
        journal = dict(
            signature=signature,
            learning_rates=rates,
            active_attempt=0,
            state="running",
            attempts=[],
            policy="numerical failure only; restart from initial seed; no score ranking",
        )
        write_json(path, journal)
    if journal["state"] == "exhausted":
        raise FloatingPointError(
            "Predeclared numerical retry budget exhausted; inspect training_attempts"
        )
    for index in range(journal["active_attempt"], len(rates)):
        attempt = out / "training_attempts" / f"attempt_{index}"
        attempt.mkdir(parents=True, exist_ok=True)
        if len(journal["attempts"]) == index:
            journal["attempts"].append(
                dict(
                    attempt=index,
                    learning_rate=rates[index],
                    state="running",
                    session_seconds=0.0,
                )
            )
        record = journal["attempts"][index]
        journal.update(active_attempt=index, state="running")
        write_json(path, journal)
        for filename in FIT_FILES:
            link = out / (filename + ".link_tmp")
            link.unlink(missing_ok=True)
            link.symlink_to(Path("training_attempts") / f"attempt_{index}" / filename)
            os.replace(link, out / filename)
        model.load_state_dict(initial_weights)
        restore_rng(initial_rng)
        model.experiment_settings = json.loads(json.dumps(initial))
        model.experiment_settings["training"]["learning_rate"] = rates[index]
        started = perf_counter()
        try:
            _fit_once(model, data, name, attempt, device, signature)
        except FloatingPointError as error:
            record.update(state="failed", reason=str(error))
            write_json(
                attempt / "failure.json",
                dict(
                    reason=str(error),
                    learning_rate=rates[index],
                    restart_from_initial_seed=True,
                    test_evaluated=False,
                ),
            )
            journal.update(
                active_attempt=index + 1 if index + 1 < len(rates) else index,
                state="retry_pending" if index + 1 < len(rates) else "exhausted",
            )
            write_json(path, journal)
            print(
                f"NUMERICAL_ATTEMPT_FAILED {data.site} H{data.horizon} attempt={index} lr={rates[index]} {error}",
                flush=True,
            )
            if index + 1 == len(rates):
                raise
        except BaseException:
            raise
        else:
            record.update(state="completed")
            for filename in FIT_FILES:
                with (
                    (attempt / filename).open("rb") as source,
                    atomic_file(out / filename) as target,
                ):
                    shutil.copyfileobj(source, target)
            write_json(
                out / "actual_training.json",
                dict(
                    initial_settings=initial,
                    actual_settings=model.experiment_settings,
                    successful_attempt=index,
                    numerical_failures=index,
                    selection="first numerically completed attempt; validation chooses epoch within attempt",
                ),
            )
            journal.update(state="completed", successful_attempt=index)
            return
        finally:
            record["session_seconds"] += perf_counter() - started
            write_json(path, journal)


def _fit_once(model, data, name, out, device, signature=None):
    model.to(device)
    training = model.experiment_settings["training"]
    epochs, patience = (training["epochs"], training["patience"])
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(model, optimizer)
    batch_size = effective_batch_size(model, data)
    best, stale, start_epoch = (np.inf, 0, 0)
    best_state, logs = (None, [])
    train_seconds, peak_gpu_bytes = (0.0, 0)
    checkpoint = out / "last.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["signature"] != signature:
            raise RuntimeError(f"Checkpoint signature mismatch in {out}")
        if saved.get("training_complete"):
            for filename, key in (
                ("best.pt", "best_sha256"),
                ("training_summary.json", "summary_sha256"),
            ):
                if sha256(out / filename) != saved[key]:
                    raise RuntimeError("Finished training checkpoint changed")
            model.load_state_dict(
                torch.load(out / "best.pt", map_location=device, weights_only=True)
            )
            return
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch, best, stale = (saved["epoch"], saved["best"], saved["stale"])
        best_state, logs = (saved["best_model"], saved["logs"])
        train_seconds, peak_gpu_bytes = (
            saved["train_seconds"],
            saved["peak_gpu_bytes"],
        )
        restore_rng(saved["rng"])
        print(
            f"Resuming {data.site} H{data.horizon} {name} after epoch {start_epoch}",
            flush=True,
        )
    origins, groups = data.pairs("train")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, epochs):
        if stale >= patience:
            break
        epoch_start = perf_counter()
        model.train()
        loss_sum, sample_count = (
            torch.zeros((), device=device, dtype=torch.float64),
            0,
        )
        component_sums = {
            key: loss_sum.clone()
            for key in ("forecast", "auxiliary", "explicit_regularization")
        }
        clip_limit = training.get("gradient_clip_norm")
        if clip_limit is not None:
            grad_norm_sum = loss_sum.clone()
            grad_norm_max = loss_sum.clone()
            clipped_batches = loss_sum.clone()
            gradient_batches = 0
            fp64_fallback_batches = 0
        learning_rate = optimizer.param_groups[0]["lr"]
        peak = data.peak.to(device)
        for batch_index, (inputs, target) in enumerate(
            batches(data, "train", batch_size, device), 1
        ):
            pred, loss, components = loss_for_batch(model, inputs, target, name, peak)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not check_finite(loss, model):
                raise FloatingPointError(
                    f"Non-finite loss/gradient in {out}, epoch {epoch + 1}, batch {batch_index}"
                )
            grad_norm = clip_training_gradients(model)
            if grad_norm is not None:
                grad_norm_sum += grad_norm.detach().double()
                grad_norm_max = torch.maximum(
                    grad_norm_max, grad_norm.detach().double()
                )
                clipped_batches += (grad_norm > clip_limit).double()
                gradient_batches += 1
                fp64_fallback_batches += int(grad_norm.dtype == torch.float64)
            optimizer.step()
            loss_sum += loss.detach().double() * len(target)
            for key, value in components.items():
                component_sums[key] += value.detach().double() * len(target)
            sample_count += len(target)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        loss_sum = loss_sum.item()
        seconds = perf_counter() - epoch_start
        scheduler.step()
        validation_start = perf_counter()
        val = predict_neural(model, data, "validation", device)
        rows, _ = evaluate(data, val, "validation")
        validation_mae = next((row["MAE"] for row in rows if row["target"] == "total"))
        objective = (
            validation_primary_objective(model, data, device)
            if name in (PRIMARY, *ABLATIONS)
            else None
        )
        score = objective["objective"] if objective is not None else validation_mae
        if not np.isfinite(score):
            raise FloatingPointError(
                f"Non-finite validation score in {out}, epoch {epoch + 1}"
            )
        logs.append(
            {
                "epoch": epoch + 1,
                "validation_MAE": validation_mae,
                "training_seconds": seconds,
                "validation_seconds": perf_counter() - validation_start,
                "training_loss": loss_sum / sample_count,
                "learning_rate": learning_rate,
                "training_samples": sample_count,
                "selection_value": score,
                "selection_metric": "validation_objective"
                if objective is not None
                else "validation_MAE",
                **{
                    f"{key}_loss": value.item() / sample_count
                    for key, value in component_sums.items()
                },
            }
        )
        if objective is not None:
            logs[-1].update(
                validation_objective=objective["objective"],
                validation_samples=objective["samples"],
                **{
                    f"validation_{key}_loss": objective[key]
                    for key in ("forecast", "auxiliary", "explicit_regularization")
                },
            )
        if clip_limit is not None:
            logs[-1].update(
                gradient_clip_norm=clip_limit,
                gradient_norm_before_clip_mean=grad_norm_sum.item() / gradient_batches,
                gradient_norm_before_clip_max=grad_norm_max.item(),
                clipped_batches=int(clipped_batches.item()),
                gradient_batches=gradient_batches,
                gradient_norm_fp64_fallback_batches=fp64_fallback_batches,
            )
        if score < best:
            best, stale = (score, 0)
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
        train_seconds += perf_counter() - epoch_start
        if device.type == "cuda":
            peak_gpu_bytes = max(
                peak_gpu_bytes, torch.cuda.max_memory_allocated(device)
            )
        saved = {
            "signature": signature,
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best": best,
            "stale": stale,
            "best_model": best_state,
            "logs": logs,
            "rng": rng_state(),
            "train_seconds": train_seconds,
            "peak_gpu_bytes": peak_gpu_bytes,
        }
        with atomic_file(checkpoint) as handle:
            torch.save(saved, handle)
        save_training_log(out, logs)
        print(
            f"{data.site} H{data.horizon} {name} epoch {epoch + 1}/{epochs} loss {loss_sum / sample_count:.6f} val_MAE {validation_mae:.6f} select_{logs[-1]['selection_metric']} {score:.6f} stale {stale}/{patience}",
            flush=True,
        )
    if best_state is None:
        raise RuntimeError(f"No valid epoch completed in {out}")
    save_training_log(out, logs)
    model.load_state_dict(best_state)
    with atomic_file(out / "best.pt") as handle:
        torch.save(best_state, handle)
    best_index = int(np.argmin([row["selection_value"] for row in logs]))
    write_json(
        out / "training_summary.json",
        {
            "parameters": sum((p.numel() for p in model.parameters())),
            "train_seconds": train_seconds,
            "completed_epochs": len(logs),
            "best_epoch": int(logs[best_index]["epoch"]),
            "selection_metric": logs[best_index]["selection_metric"],
            "best_selection_value": float(best),
            "best_validation_objective": float(best)
            if name in (PRIMARY, *ABLATIONS)
            else None,
            "best_validation_MAE": float(min((row["validation_MAE"] for row in logs))),
            "selected_validation_MAE": float(logs[best_index]["validation_MAE"]),
            "device": str(device),
            "peak_gpu_bytes": peak_gpu_bytes if device.type == "cuda" else None,
            "torch_version": torch.__version__,
            "optimizer": training["optimizer"],
            "settings": model.experiment_settings,
            "optimizer_training_seconds": sum(
                (row["training_seconds"] for row in logs)
            ),
            "validation_seconds": sum((row["validation_seconds"] for row in logs)),
            "timing_scope": "synchronized process wall time, not exclusive GPU kernel time",
        },
    )
    with atomic_file(checkpoint) as handle:
        torch.save(
            dict(
                signature=signature,
                training_complete=True,
                best_sha256=sha256(out / "best.pt"),
                summary_sha256=sha256(out / "training_summary.json"),
            ),
            handle,
        )


def make_optimizer(model):
    training = model.experiment_settings["training"]
    factory = getattr(torch.optim, training["optimizer"])
    return factory(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )


def make_scheduler(model, optimizer):
    """Native epoch-end schedules; CycleNet type3 decays by .8, DAG/GCG by .9."""
    training = model.experiment_settings["training"]
    kind = training["scheduler"]
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, training["epochs"])
    if kind == "type1":
        multiplier = lambda epoch: 0.5 ** max(epoch - 1, 0)
    elif kind in ("type3", "cycle_type3"):
        base = 0.8 if kind == "cycle_type3" else 0.9
        multiplier = lambda epoch: base ** max(epoch - 3, 0)
    else:
        raise ValueError(f"Unknown native scheduler: {kind}")
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def effective_batch_size(model, data):
    size = model.experiment_settings["training"]["batch_size"]
    if getattr(model, "grouped_channels", False):
        return size * data.groups
    if size % data.groups:
        raise ValueError("Target-window batch size must keep full origins together")
    return size


def saved_settings(folder):
    return json.loads((Path(folder) / "config.json").read_text())["settings"]


def make_model(name, data, settings=None):
    settings = resolve(name, data.site, settings)
    if name in CANDIDATES:
        model = CandidateBaseline(
            name,
            data.horizon,
            len(data.weather_names),
            data.cal.shape[1],
            settings["network"],
        )
    else:
        model = (
            AdaCycle(data.horizon, data.thermal.size(1), data.groups, name)
            if name in (PRIMARY, *ABLATIONS)
            else Baseline(name, data.horizon, data.groups, settings["network"])
        )
    model.experiment_settings = settings
    model.explicit_l2 = settings["training"]["explicit_L2"]
    return model


def job_directory(results, job):
    return (
        Path(results)
        / job["site"]
        / f"H{job['horizon']}"
        / f"seed{job['seed']}"
        / job["model"].replace("/", "_")
    )


def run(site, horizon, seed, name, device, results=RESULTS, data=None, settings=None):
    out = job_directory(
        results, dict(site=site, horizon=horizon, seed=seed, model=name)
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".job.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is already running {out}") from error
        configuration = job_configuration(site, horizon, seed, name, device, settings)
        if completed_job(out, configuration):
            print(f"Verified completed {site} H{horizon} seed{seed} {name}", flush=True)
            return
        write_json(out / "config.json", configuration)
        data = (
            Data(
                site, horizon, grouped=name != "AdaCycle-w/o-Cluster", allow_test=False
            )
            if data is None
            else data
        )
        expected_targets = (
            ["load_kWh"] if name == "AdaCycle-w/o-Cluster" else ["C1", "C2", "C3", "C4"]
        )
        if data.target_names != expected_targets:
            raise ValueError("Data grouping does not match the selected model")
        save_preprocessing(data, out)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = make_model(name, data, configuration["settings"])
        model.evaluation_seed = seed
        fit(model, data, name, out, device, configuration["signature"])
        forecast = predict_neural(model, data, "validation", device)
        rows, actual = evaluate(data, forecast, "validation")
        metrics = [
            dict(
                site=site,
                horizon=horizon,
                seed=seed,
                model=name,
                split="validation",
                **row,
            )
            for row in rows
        ]
        with atomic_file(out / "validation.npz") as handle:
            np.savez_compressed(
                handle,
                origins=data.origins["validation"].numpy(),
                actual=actual,
                forecast=forecast,
            )
        with atomic_file(out / "metrics.csv", "w") as handle:
            pd.DataFrame(metrics).to_csv(handle, index=False)
        names = (
            "config.json",
            "metrics.csv",
            "validation.npz",
            "preprocessing.npz",
            "training_summary.json",
            "best.pt",
            "last.pt",
            "training.csv",
        )
        if name == "GCGNet":
            names += ("actual_training.json", "numerical_retry.json")
            names += tuple(
                (
                    str(p.relative_to(out))
                    for p in sorted((out / "training_attempts").rglob("*"))
                    if p.is_file() and (not p.name.endswith(".tmp"))
                )
            )
        artifacts = {name: sha256(out / name) for name in names}
        write_json(
            out / "complete.json",
            {"signature": configuration["signature"], "artifacts": artifacts},
        )
        print(site, horizon, seed, name, "completed", flush=True)


def configure_runtime(device_name="auto", threads=2):
    if threads < 1:
        raise ValueError("threads must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if device_name == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA was requested but is unavailable")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)
