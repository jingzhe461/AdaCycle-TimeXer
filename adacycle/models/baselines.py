"""Adapters for the five fixed reference baselines."""

from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from ..config import (
    NETWORKS,
    CANDIDATES,
    CANDIDATE_SETTINGS,
    D_MODEL,
    DROPOUT,
    HEADS,
    L,
    LAYERS,
    PATCH,
)
from .cyclenet import Model as CycleNet
from .timexer import Model as TimeXer
from .dag import DAGModel
from .gcgnet import GCGNetModel
from .crosslinear import Model as CrossLinear


class Baseline(nn.Module):
    def __init__(self, name, horizon, groups=1, network=None):
        super().__init__()
        if name not in ("CycleNet", "TimeXer"):
            raise ValueError(f"Unsupported baseline: {name}")
        self.name = name
        self.groups = groups
        self.grouped_channels = name == "CycleNet"
        cfg = SimpleNamespace(
            seq_len=L,
            pred_len=horizon,
            cycle=L,
            enc_in=groups if name == "CycleNet" else 1,
            c_out=1,
            label_len=0,
            model_type="linear",
            d_model=D_MODEL,
            use_revin=True,
            task_name="long_term_forecast",
            features="MS",
            use_norm=1,
            patch_len=PATCH,
            dropout=DROPOUT,
            embed="timeF",
            freq="h",
            factor=1,
            n_heads=HEADS,
            d_ff=2 * D_MODEL,
            activation="gelu",
            e_layers=LAYERS,
        )
        for key, value in (NETWORKS[name] if network is None else network).items():
            setattr(cfg, key, value)
        factory = {"CycleNet": CycleNet, "TimeXer": TimeXer}[name]
        self.network = factory(cfg)

    def forward(self, batch):
        load, weather, calendar, _, _, _, phase, group = batch
        if self.name == "CycleNet":
            # Loader keeps each origin's C1..C4 together, including shuffling.
            if len(load) % self.groups or not torch.equal(
                group,
                torch.arange(self.groups, device=group.device).repeat(
                    len(load) // self.groups
                ),
            ):
                raise ValueError(
                    "CycleNet requires complete, ordered channels for each origin"
                )
            x = load.reshape(-1, self.groups, L).transpose(1, 2)
            cycle_index = phase[:: self.groups, 0] % self.network.cycle_len
            y = self.network(x, cycle_index)
            return y.transpose(1, 2).reshape(len(load), -1)
        return self.network(
            torch.cat((weather[:, :L], load.unsqueeze(-1)), dim=-1),
            calendar[:, :L],
            None,
            None,
        ).squeeze(-1)


def configuration(name, horizon, weather_dim, calendar_dim=10, network=None):
    if name not in CANDIDATES or min(weather_dim, calendar_dim) < 1:
        raise ValueError("Invalid candidate or exogenous dimensions")
    cfg = SimpleNamespace(
        seq_len=L,
        pred_len=horizon,
        enc_in=1 + weather_dim + calendar_dim,
        dec_in=1 + weather_dim + calendar_dim,
        series_dim=1,
        d_model=D_MODEL,
        d_ff=2 * D_MODEL,
        n_heads=HEADS,
        e_layers=LAYERS,
        patch_len=PATCH,
        dropout=DROPOUT,
        factor=1,
        activation="gelu",
        task_name="long_term_forecast",
        features="MS",
        **CANDIDATE_SETTINGS[name],
    )
    for key, value in (NETWORKS[name] if network is None else network).items():
        setattr(cfg, key, value)
    return cfg


class CandidateBaseline(nn.Module):
    def __init__(self, name, horizon, weather_dim, calendar_dim=10, network=None):
        super().__init__()
        self.name, self.horizon = name, horizon
        self.weather_dim, self.calendar_dim = weather_dim, calendar_dim
        self.config = configuration(name, horizon, weather_dim, calendar_dim, network)
        if name == "DAG":
            self.config.criterion = nn.L1Loss()
        self.network = {
            "DAG": DAGModel,
            "GCGNet": GCGNetModel,
            "CrossLinear": CrossLinear,
        }[name](self.config)
        self.stochastic_evaluation = name == "GCGNet"
        self.evaluation_seed = (
            42  # overwritten with the job seed by training/evaluation
        )

    def inputs(self, batch):
        load, weather, calendar, *_ = batch
        if (
            load.ndim != 2
            or load.shape[1] != L
            or weather.shape != (len(load), L + self.horizon, self.weather_dim)
            or calendar.shape != (len(load), L + self.horizon, self.calendar_dim)
        ):
            raise ValueError(
                "Candidate input must be L load hours and L+H weather/calendar hours"
            )
        exogenous = torch.cat((weather, calendar), dim=-1)
        if self.name == "CrossLinear":
            # Official MS contract: predicted target is the LAST channel.
            history = torch.cat((exogenous[:, :L], load.unsqueeze(-1)), dim=-1)
            return history, None
        # Official DAG/GCGNet contract: endogenous channels come FIRST.
        history = torch.cat((load.unsqueeze(-1), exogenous[:, :L]), dim=-1)
        return history, exogenous[:, L:]

    def _compute(self, batch, target=None):
        history, future_exogenous = self.inputs(batch)
        if self.name == "CrossLinear":
            prediction = self.network(history, None, None, None)
            auxiliary = prediction.new_zeros(())
        elif self.name == "DAG":
            prediction, auxiliary = self.network(history, future_exogenous)
        else:
            if not self.training and target is not None:
                raise ValueError("Future load labels are forbidden during evaluation")
            prediction, auxiliary = self.network(
                history,
                future_exogenous,
                None if target is None else target.unsqueeze(-1),
            )
        if prediction.shape != (len(history), self.horizon, 1):
            raise ValueError(f"Unexpected {self.name} output shape: {prediction.shape}")
        return prediction.squeeze(-1), auxiliary

    def forward(self, batch):
        # GCGNet in training mode must be called via training_objective.
        return self._compute(batch)[0]

    def training_objective(self, batch, target):
        if not self.training:
            raise RuntimeError("Training objective requested in evaluation mode")
        prediction, auxiliary = self._compute(batch, target)
        if prediction.shape != target.shape:
            raise ValueError("Target shape mismatch")
        forecast = (
            F.mse_loss(prediction, target)
            if self.name == "CrossLinear"
            else F.l1_loss(prediction, target)
        )
        # DAG core already applies beta. GCGNet returns the original sum of
        # graph alignment, MoE, generator KL and graph KL losses, each weight 1.
        return (
            prediction,
            forecast + auxiliary,
            {
                "forecast": forecast,
                "auxiliary": auxiliary,
                "explicit_regularization": prediction.new_zeros(()),
            },
        )
