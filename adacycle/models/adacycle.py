"""AdaCycle-TimeXer and the three retained component ablations."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..config import L, D_MODEL, PATCH, HEADS, DROPOUT, LAYERS, CONDITION_DIM


class CalendarGate(nn.Module):
    """Section 4.2: sigmoid(w_alpha.T @ calendar + b_alpha)."""

    def __init__(self, calendar_dim=10):
        super().__init__()
        self.linear = nn.Linear(calendar_dim, 1)

    def forward(self, calendar):
        return self.linear(calendar).squeeze(-1).sigmoid()


class VariationalDropout(nn.Module):
    """One dropout mask per example and feature, shared across time."""

    def forward(self, x):
        if not self.training:
            return x
        keep = 1 - DROPOUT
        mask = x.new_empty(x.shape[0], 1, x.shape[-1]).bernoulli_(keep) / keep
        return x * mask


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            D_MODEL, HEADS, dropout=DROPOUT, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            D_MODEL, HEADS, dropout=DROPOUT, batch_first=True
        )
        self.self_norm = nn.LayerNorm(D_MODEL)
        self.cross_norm = nn.LayerNorm(D_MODEL)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, tokens, exogenous):
        self_result, _ = self.self_attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.self_norm(tokens + self.dropout(self_result))
        global_token = tokens[:, -1:]
        result, _ = self.cross_attn(
            global_token,
            exogenous,
            exogenous,
            need_weights=False,
            average_attn_weights=False,
        )
        global_token = self.cross_norm(global_token + self.dropout(result))
        return torch.cat((tokens[:, :-1], global_token), dim=1)


class AdaCycle(nn.Module):
    def __init__(self, horizon, thermal_dim, groups, variant="AdaCycle-TimeXer"):
        super().__init__()
        allowed = (
            "AdaCycle-TimeXer",
            "AdaCycle-w/o-RCF",
            "AdaCycle-w/o-Cluster",
            "AdaCycle-StaticCycle",
        )
        if variant not in allowed:
            raise ValueError(f"Unsupported release variant: {variant}")
        self.horizon = horizon
        self.dynamic = variant not in ("AdaCycle-w/o-RCF", "AdaCycle-StaticCycle")
        self.use_group = variant != "AdaCycle-w/o-Cluster"
        if self.use_group:
            self.cluster = nn.Embedding(groups, D_MODEL)
            self.project_cluster = nn.Linear(D_MODEL, D_MODEL)
        if self.dynamic:
            self.prototypes = nn.Parameter(torch.zeros(2, PATCH))
            self.alpha = CalendarGate()
            self.conditions = nn.Sequential(
                nn.Linear(thermal_dim + D_MODEL * self.use_group, CONDITION_DIM),
                nn.LayerNorm(CONDITION_DIM),
                nn.GELU(),
                nn.Linear(CONDITION_DIM, CONDITION_DIM),
                nn.LayerNorm(CONDITION_DIM),
                nn.GELU(),
            )
            self.gamma_beta = nn.Linear(CONDITION_DIM, 2)
        elif variant == "AdaCycle-StaticCycle":
            self.week = nn.Parameter(torch.zeros(L))

        self.patch = nn.Linear(PATCH, D_MODEL, bias=False)
        self.global_token = nn.Parameter(torch.randn(1, 1, D_MODEL))
        pos = torch.arange(L // PATCH).float()[:, None]
        freq = torch.exp(-math.log(10000) * torch.arange(0, D_MODEL, 2) / D_MODEL)
        encoding = torch.stack(
            ((pos * freq).sin(), (pos * freq).cos()), dim=-1
        ).flatten(1)
        self.register_buffer("position", encoding)
        self.token_dropout = nn.Dropout(DROPOUT)
        self.exogenous = nn.Linear(L + horizon, D_MODEL)
        self.encoder = nn.ModuleList([EncoderLayer() for _ in range(LAYERS)])
        self.project_residual = nn.Linear((L // PATCH) * D_MODEL + 4, D_MODEL)
        branches = 2 + self.use_group
        self.gates = nn.ModuleList(
            [nn.Linear(D_MODEL, D_MODEL) for _ in range(branches)]
        )
        self.head = nn.Linear(D_MODEL, D_MODEL)
        self.variational_dropout = VariationalDropout()
        self.out = nn.Linear(D_MODEL, horizon)

    def period(self, calendar, thermal, hour, phase, embedding):
        if self.dynamic:
            alpha = self.alpha(calendar)
            base = (1 - alpha) * self.prototypes[0, hour] + alpha * self.prototypes[
                1, hour
            ]
            if embedding is not None:
                condition = torch.cat(
                    (thermal, embedding[:, None].expand(-1, thermal.size(1), -1)),
                    dim=-1,
                )
            else:
                condition = thermal
            scale, bias = self.gamma_beta(self.conditions(condition)).unbind(-1)
            gamma = 1 + scale.tanh()
            cycle = gamma * base + bias
        else:
            base = (
                self.week[phase]
                if hasattr(self, "week")
                else torch.zeros_like(hour, dtype=thermal.dtype)
            )
            cycle = base
        return cycle

    def forecast_residual(
        self, history_residual, weather, calendar, history, embedding
    ):
        patch = self.patch(history_residual.unfold(-1, PATCH, PATCH)) + self.position
        tokens = self.token_dropout(
            torch.cat(
                (patch, self.global_token.expand(len(history_residual), -1, -1)), dim=1
            )
        )
        channels = torch.cat((weather, calendar), dim=-1)
        external = self.token_dropout(self.exogenous(channels.transpose(1, 2)))
        for layer in self.encoder:
            tokens = layer(tokens, external)
        residual_context = torch.cat((tokens[:, :-1].flatten(1), history), dim=-1)
        features = [self.project_residual(residual_context)]
        features.append(tokens[:, -1])
        if embedding is not None:
            features.append(self.project_cluster(embedding))
        fused = torch.stack(
            [gate(x).sigmoid() * x for gate, x in zip(self.gates, features)]
        ).sum(0)
        hidden = F.gelu(self.head(fused))
        # Each lead has its own row of output weights. The same sampled mask
        # applies to the hidden features for all leads of one example.
        hidden = self.variational_dropout(hidden[:, None].expand(-1, self.horizon, -1))
        residual = torch.einsum("bhd,hd->bh", hidden, self.out.weight) + self.out.bias
        return residual

    def forward(self, batch):
        load, weather, calendar, thermal, history, hour, phase, group = batch
        embedding = self.cluster(group) if self.use_group else None
        cycle = self.period(calendar, thermal, hour, phase, embedding)
        residual = self.forecast_residual(
            load - cycle[:, :L], weather, calendar, history, embedding
        )
        return cycle[:, L:] + residual
