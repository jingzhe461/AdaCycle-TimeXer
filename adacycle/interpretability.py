"""Frozen-model computations used by manuscript Figure 7.

The raw-input adapter, coalition evaluation, permutation estimator and calendar
window selection retain the algorithms used in the completed November study.
This module exports grouped SHAP and the intrinsic decomposition only. It never
trains a model, selects a checkpoint or treats future load as an input player.
"""

from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import L, PATCH


class ForecastAdapter(nn.Module):
    """Explain raw input channels while recomputing their derived descendants.

    Shape: (batch, L+H, load groups + weather + calendar). Future load cells
    are structural zeros, never passed to the model or admitted as players.
    Pre-window EMA state, cluster identity and timestamp indices are fixed.
    """

    def __init__(self, model, data, origin, device="cpu", target_group=None):
        super().__init__()
        self.model, self.data, self.origin = (model, data, int(origin))
        self.device = torch.device(device)
        self.g, self.w = (data.groups, len(data.weather_names))
        self.h, self.t = (data.horizon, L + data.horizon)
        self.target_group = target_group
        groups = torch.arange(self.g)
        batch, truth = data.batch(torch.full_like(groups, self.origin), groups)
        self.anchor = tuple((v.to(self.device) for v in batch))
        physical_truth = (
            truth.to(self.device) * data.sd.to(self.device)[:, None]
            + data.mean.to(self.device)[:, None]
        )
        self.truth = (
            physical_truth.sum(0)
            if target_group is None
            else physical_truth[target_group]
        )
        self.names = (
            ["load:" + n for n in data.target_names]
            + list(data.weather_names)
            + list(data.calendar.columns)
        )
        self.x = self.encode(batch).to(self.device)
        self.sd, self.mean = (data.sd.to(self.device), data.mean.to(self.device))
        self.ws = data.weather_sd.to(self.device)
        self.hs, self.hm = (
            data.history_sd.to(self.device),
            data.history_mean.to(self.device),
        )
        self.ts, self.tm = (
            data.thermal_sd.to(self.device),
            data.thermal_mean.to(self.device),
        )
        self.temp_cols = [data.weather_names.index(n) for n in data.temperature_names]
        lag = (
            torch.arange(self.t, device=self.device)[:, None]
            - torch.arange(self.t, device=self.device)[None]
        )
        self.ema_kernel = torch.where(
            lag >= 0, 2 / 7 * (5 / 7) ** lag.clamp_min(0), 0.0
        )
        self.continuous = torch.zeros(
            self.t, len(self.names), dtype=torch.bool, device=self.device
        )
        self.continuous[:L, : self.g] = True
        self.continuous[:, self.g : self.g + self.w] = True
        self.all_players = self.continuous.clone()
        self.all_players[:, self.g + self.w :] = True

    def encode(self, batch):
        loads = torch.cat((batch[0].T, batch[0].new_zeros(self.h, self.g)), 0)
        return torch.cat((loads, batch[1][0], batch[2][0]), -1)[None]

    def reference(self, quantile=0.5, calendar=True):
        origins = self.data.origins["train"]
        origins = origins[self.data.hour[origins] == self.data.hour[self.origin]]
        ref = int(origins[round((len(origins) - 1) * quantile)])
        groups = torch.arange(self.g)
        batch, _ = self.data.batch(torch.full_like(groups, ref), groups)
        baseline = self.encode(batch).to(self.device)
        if not calendar:
            baseline[:, :, self.g + self.w :] = self.x[:, :, self.g + self.w :]
        return (baseline, ref)

    def inputs(self, x):
        b = len(x)
        load = x[:, :L, : self.g].transpose(1, 2)
        weather = x[:, :, self.g : self.g + self.w]
        cal = x[:, :, self.g + self.w :]
        delta_t = (weather - self.anchor[1][0])[..., self.temp_cols] * self.ws[
            self.temp_cols
        ]
        original_thermal = self.anchor[3][0] * self.ts + self.tm
        n = len(self.temp_cols)
        temperature = original_thermal[None, :, :n] + delta_t
        ema = original_thermal[None, :, 3 * n : 4 * n] + self.ema_kernel @ delta_t
        thermal = torch.cat(
            (temperature, (temperature - 20).relu(), (16 - temperature).relu(), ema), -1
        )
        thermal = (thermal - self.tm) / self.ts
        physical = load * self.sd[None, :, None] + self.mean[None, :, None]
        prev, last = (physical[:, :, -25], physical[:, :, -1])
        valid = prev != 0
        ratio = (last - prev) / torch.where(valid, prev, torch.ones_like(prev))
        history = torch.stack(
            (
                physical.mean(-1),
                physical.std(-1, unbiased=False),
                physical[:, :, -24:].amax(-1) - physical[:, :, -24:].amin(-1),
                torch.where(valid, ratio, torch.zeros_like(ratio)),
            ),
            -1,
        )
        history = (history - self.hm) / self.hs

        def expand(value):
            return (
                value[:, None]
                .expand(-1, self.g, -1, -1)
                .reshape(b * self.g, *value.shape[1:])
            )

        return (
            load.reshape(b * self.g, L),
            expand(weather),
            expand(cal),
            expand(thermal),
            history.reshape(b * self.g, 4),
            self.anchor[5].repeat(b, 1),
            self.anchor[6].repeat(b, 1),
            self.anchor[7].repeat(b),
        )

    def forward(self, x):
        y = self.model(self.inputs(x)).reshape(len(x), self.g, self.h)
        physical = y * self.sd[None, :, None] + self.mean[None, :, None]
        return (
            physical.sum(1)
            if self.target_group is None
            else physical[:, self.target_group]
        )

    def check_identity(self):
        with torch.no_grad():
            direct = self.model(self.anchor) * self.sd[:, None] + self.mean[:, None]
            direct = (
                direct.sum(0)
                if self.target_group is None
                else direct[self.target_group]
            )
            adapted = self(self.x)[0]
            torch.testing.assert_close(adapted, direct, rtol=2e-05, atol=0.002)
        return float((adapted - direct).abs().max())

    def groups(self, temporal=False):
        """A disjoint partition, never one Shapley player per correlated derived input."""
        masks, names = ([], [])

        def add(name, start, end, columns):
            mask = torch.zeros_like(self.all_players)
            mask[start:end, columns] = True
            if mask.any():
                masks.append(mask)
                names.append(name)

        if temporal:
            raise ValueError("Only the manuscript grouped SHAP game is supported")
        for start in range(0, L, 24):
            add(f"Past load day {start // 24 - 7}", start, start + 24, slice(0, self.g))
        weather_groups = {}
        for j, name in enumerate(self.data.weather_names):
            kind = name.split("_")[0] if self.data.site == "Panama" else name
            weather_groups.setdefault(kind, []).append(self.g + j)
        for name, columns in weather_groups.items():
            for start, end, label in [(0, L, "Historical"), (L, self.t, "Future")]:
                add(label + " " + name, start, end, columns)
        off = self.g + self.w
        for name, cols in [
            ("Clock", [0, 1]),
            ("Weekday and weekend", [2, 3, 4]),
            ("Month", [5, 6]),
            ("Holiday regime and school recess", [7, 8, 9]),
        ]:
            add(name, 0, self.t, [off + j for j in cols])
        stacked = torch.stack(masks)
        assert torch.equal(stacked.sum(0), self.all_players.long())
        return (names, stacked)


def evaluate_chunks(model, values, batch_size=64):
    """Fixed batch shape keeps the numerical coalition game consistent.

    Padding is repeated input and discarded, never an extra sample/player.
    Models must be in evaluation mode (no batch-dependent training statistics).
    """
    with torch.no_grad():
        results = []
        for v in values.split(batch_size):
            count = len(v)
            if count < batch_size:
                v = torch.cat((v, v[-1:].expand(batch_size - count, *v.shape[1:])))
            results.append(model(v)[:count].detach())
        return torch.cat(results)


def permutation_shap(
    model, x, baseline, masks, permutations=16, seed=42, batch_size=64
):
    """Uniform permutation estimator; one permutation shared across all leads.

    Each path telescopes exactly. Standard error is Monte Carlo error across
    independent permutations, not across test samples or model seeds.
    """
    if len(x) != 1 or baseline.shape != x.shape:
        raise ValueError("One explained window and one reference are required")
    m = len(masks)
    rng = np.random.default_rng(seed)
    samples = []
    endpoints = evaluate_chunks(model, torch.cat((baseline, x)), batch_size)
    for _ in range(permutations):
        order = rng.permutation(m)
        state = baseline.clone()
        pending, predictions = ([state.clone()], [])
        for index in order:
            state[:, masks[index]] = x[:, masks[index]]
            pending.append(state.clone())
            if len(pending) >= batch_size:
                predictions.append(
                    evaluate_chunks(model, torch.cat(pending), batch_size)
                )
                pending = []
        if pending:
            predictions.append(evaluate_chunks(model, torch.cat(pending), batch_size))
        path = torch.cat(predictions)
        allocation = torch.empty(m, path.shape[-1], device=x.device, dtype=path.dtype)
        allocation[torch.as_tensor(order, device=x.device)] = path[1:] - path[:-1]
        samples.append(allocation)
    samples = torch.stack(samples)
    phi = samples.mean(0)
    se = (
        samples.std(0, unbiased=True) / permutations**0.5
        if permutations > 1
        else torch.full_like(phi, float("nan"))
    )
    error = phi.sum(0) - (endpoints[1] - endpoints[0])
    torch.testing.assert_close(
        phi.sum(0), endpoints[1] - endpoints[0], rtol=5e-05, atol=0.005
    )
    return (phi, se, endpoints, error)


def decomposition_window(data):
    origins = data.origins["test"].numpy()
    days = origins[data.index[origins].hour == 0]
    dates = data.calendar.iloc[days]
    holiday = dates.holiday.eq(1).to_numpy()
    regular = (
        ~dates[["holiday", "weekend", "pre_post_holiday", "is_school"]]
        .eq(1)
        .any(axis=1)
        .to_numpy()
    )
    temperature = (
        data.temp.mean(1).numpy()[days[:, None] + np.arange(PATCH)].max(axis=1)
    )
    hot = (temperature >= np.quantile(temperature, 0.9)) & ~holiday
    choices = []
    for i in range(len(days) - 9):
        take = slice(i, i + 10)
        orderly = any(
            (
                regular[i:j].any() and holiday[j + 1 : i + 10].any()
                for j in np.flatnonzero(hot[take]) + i
            )
        )
        choices.append(
            (orderly, bool(holiday[take].any()), temperature[take].max(), days[i])
        )
    orderly, _, _, start = max(choices)
    return (start, orderly)


@contextmanager
def _frozen_inference(model, *, disable_fastpath=False):
    """Freeze parameters during inference and restore caller/runtime state."""
    if model.training:
        raise ValueError("Interpretability requires a model in eval() mode")
    gradients = [parameter.requires_grad for parameter in model.parameters()]
    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if disable_fastpath:
            torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            yield
    finally:
        for parameter, required in zip(model.parameters(), gradients):
            parameter.requires_grad_(required)
        if disable_fastpath:
            torch.backends.mha.set_fastpath_enabled(previous_fastpath)


def _require_main_model(model):
    if not getattr(model, "dynamic", False) or not getattr(model, "use_group", False):
        raise ValueError(
            "The manuscript explanations require the complete AdaCycle-TimeXer model"
        )
    if tuple(model.prototypes.shape) != (2, PATCH):
        raise ValueError("Expected the two learned 24-hour cycle prototypes")


def decomposition_tables(model, data):
    """Return the original 10-day intrinsic tables without altering the model.

    Cross-attention temporarily requests weights to retain the numerical forward
    path of the original ``explain=True`` implementation. The weights themselves
    are discarded; all hooks are removed even when computation fails.
    """
    _require_main_model(model)
    device = next(model.parameters()).device
    handles = []

    def capture_path(module, args, kwargs):
        kwargs = dict(kwargs)
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False
        return args, kwargs

    with _frozen_inference(model):
        try:
            for layer in model.encoder:
                handles.append(
                    layer.cross_attn.register_forward_pre_hook(
                        capture_path, with_kwargs=True
                    )
                )
            start, orderly = decomposition_window(data)
            days = torch.arange(start, start + 10 * PATCH, PATCH)
            obs = days.repeat_interleave(data.groups)
            group = torch.arange(data.groups).repeat(len(days))
            batch, _ = data.batch(obs, group)
            batch = tuple(value.to(device) for value in batch)
            load, weather, calendar, thermal, history, hour, phase, model_group = batch
            embedding = model.cluster(model_group)
            alpha = model.alpha(calendar)
            base = (1 - alpha) * model.prototypes[0, hour] + alpha * model.prototypes[
                1, hour
            ]
            condition = torch.cat(
                (thermal, embedding[:, None].expand(-1, thermal.size(1), -1)), dim=-1
            )
            scale, bias = model.gamma_beta(model.conditions(condition)).unbind(-1)
            gamma = 1 + scale.tanh()
            cycle = gamma * base + bias
            residual = model.forecast_residual(
                load - cycle[:, :L], weather, calendar, history, embedding
            )
            prediction = cycle[:, L:] + residual
            adjustment = cycle - base
            prediction, base, adjustment, residual, alpha, gamma = (
                value[:, :PATCH]
                for value in (
                    prediction,
                    base[:, L:],
                    adjustment[:, L:],
                    residual,
                    alpha[:, L:],
                    gamma[:, L:],
                )
            )
            scale = data.sd[group, None].to(device)
            level = data.mean[group, None].to(device)

            def total(values):
                return (
                    values.reshape(len(days), data.groups, PATCH)
                    .sum(1)
                    .flatten()
                    .cpu()
                    .numpy()
                )

            time = data.index[start : start + 10 * PATCH]
            decomposition = pd.DataFrame(
                {
                    "actual": data.actual[start : start + 10 * PATCH].sum(1),
                    "base": total(base * scale + level),
                    "modulation": total(adjustment * scale),
                    "residual": total(residual * scale),
                    "forecast": total(prediction * scale + level),
                    "is_holiday": data.calendar.holiday.iloc[
                        start : start + 10 * PATCH
                    ].to_numpy(),
                    "observed_temperature": data.temp[start : start + 10 * PATCH]
                    .mean(1)
                    .numpy(),
                },
                index=time,
            )
            np.testing.assert_allclose(
                decomposition[["base", "modulation", "residual"]].sum(axis=1),
                decomposition.forecast,
                rtol=2e-6,
                atol=1e-3,
            )
            coefficients = pd.DataFrame(
                {
                    "target": np.repeat(
                        time.to_numpy().reshape(10, 1, PATCH), data.groups, axis=1
                    ).flatten(),
                    "cluster": np.repeat(
                        np.asarray(data.target_names)[group.numpy()], PATCH
                    ),
                    "alpha": alpha.flatten().cpu().numpy(),
                    "gamma": gamma.flatten().cpu().numpy(),
                }
            )
            prototypes = model.prototypes.detach().cpu().numpy()
            prototype_table = pd.DataFrame(
                {
                    "hour": np.arange(PATCH),
                    "prototype_0": prototypes[0],
                    "prototype_1": prototypes[1],
                }
            )
            window = dict(
                start=str(time[0]),
                end=str(time[-1]),
                regular_then_hot_then_holiday=bool(orderly),
                model_horizon=data.horizon,
                displayed_leads=list(range(1, 25)),
                selection="calendar and observed temperature only; no model error selection",
                mean_allocation="training mean added once to calendar base; other components scaled only",
            )
            return dict(
                decomposition=decomposition,
                cycle_coefficients=coefficients,
                cycle_prototypes=prototype_table,
                window=window,
            )
        finally:
            for handle in handles:
                handle.remove()


def grouped_shap_tables(
    model, data, device="cpu", samples=12, permutations=16, batch_size=32, shap_seed=42
):
    """Explain uniform test origins with the original raw-input grouped game.

    ``reference_quantile=0.5`` selects the middle chronological training origin
    sharing the explained clock hour, not an elementwise feature median. The
    permutation seed is independent of the model's training seed. Values and
    Monte Carlo standard errors are exported for every forecast lead.
    """
    _require_main_model(model)
    for name, value in [
        ("samples", samples),
        ("permutations", permutations),
        ("batch_size", batch_size),
    ]:
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if model.training:
        raise ValueError("Interpretability requires a model in eval() mode")
    model = model.to(device)
    test = data.origins["test"]
    origins = [
        int(test[i])
        for i in np.unique(np.linspace(0, len(test) - 1, samples).astype(int))
    ]
    rows, numerical = [], []
    with _frozen_inference(model, disable_fastpath=True):
        for origin in origins:
            adapter = ForecastAdapter(model, data, origin, device)
            identity = adapter.check_identity()
            baseline, reference = adapter.reference(0.5)
            names, masks = adapter.groups()
            if masks[:, L:, : data.groups].any():
                raise ValueError("Future load cells must never be SHAP players")
            phi, se, endpoints, error = permutation_shap(
                adapter,
                adapter.x,
                baseline,
                masks,
                permutations=permutations,
                seed=shap_seed,
                batch_size=batch_size,
            )
            phi_cpu, se_cpu = phi.cpu().numpy(), se.cpu().numpy()
            for index, name in enumerate(names):
                rows.extend(
                    dict(
                        origin=origin,
                        sample_type="uniform",
                        scheme="grouped",
                        reference_quantile=0.5,
                        feature=name,
                        lead=lead + 1,
                        contribution=float(phi_cpu[index, lead]),
                        monte_carlo_SE=float(se_cpu[index, lead]),
                    )
                    for lead in range(data.horizon)
                )
            numerical.append(
                dict(
                    origin=origin,
                    method="grouped_SHAP",
                    adapter_identity_error=identity,
                    max_additivity_error=float(error.abs().max()),
                    reference_origin=reference,
                )
            )
    table = pd.DataFrame(
        rows,
        columns=[
            "origin",
            "sample_type",
            "scheme",
            "reference_quantile",
            "feature",
            "lead",
            "contribution",
            "monte_carlo_SE",
        ],
    )
    ranking = (
        table.groupby("feature")
        .contribution.apply(lambda values: values.abs().mean())
        .sort_values()
    )
    ranking = ranking.rename("mean_abs_contribution").reset_index()
    checks = dict(
        profile=dict(
            samples=samples,
            permutations=permutations,
            batch_size=batch_size,
            shap_seed=shap_seed,
        ),
        origins=origins,
        sample_type="uniform",
        numerical=numerical,
        selection="uniform test origins; no annual peak or model-error selection",
        reference="middle chronological training origin with matching clock hour",
        future_load_players=False,
        derived_features="CDH, HDH, EMA and history statistics recomputed after raw-input interventions",
        output="physical total load summed across clusters for every forecast lead",
    )
    return dict(grouped_shap=table, grouped_ranking=ranking, checks=checks)
