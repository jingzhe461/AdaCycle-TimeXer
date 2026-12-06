"""Pinned dag implementation; historical modules consolidated without changing computations."""

from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .layers import PositionalEmbedding, TriangularCausalMask


class CompressAndProject(nn.Module):
    def __init__(self, dim, seq_len, d_model):
        super().__init__()
        # batch, seq_len, dim
        self.linear_to_m = nn.Linear(dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(seq_len, seq_len * 2), nn.ReLU(), nn.Linear(seq_len * 2, d_model)
        )
        # self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.1, std=1e-3)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        # x: [B, m, n]
        x = self.linear_to_m(x).squeeze(-1)
        x = self.mlp(x)
        return x


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Backbone, Input encoding: projection of feature vectors onto a d-dim vector space
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars


class FullAttention(nn.Module):
    def __init__(
        self,
        mask_flag=True,
        factor=5,
        scale=None,
        attention_dropout=0.1,
        output_attention=False,
    ):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(
        self,
        queries,
        keys,
        values,
        attn_mask,
        exog_attn=None,
        attn_alpha=0.5,
        tau=None,
        delta=None,
    ):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1.0 / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        A_before_dropout = torch.softmax(scale * scores, dim=-1)
        if exog_attn is not None:
            # A_before_dropout = (1.0 - attn_alpha) * A_before_dropout + attn_alpha * exog_attn TODO
            A_before_dropout = A_before_dropout + attn_alpha * exog_attn
            A_before_dropout = torch.softmax(A_before_dropout, dim=-1)
        A = self.dropout(A_before_dropout)

        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return V.contiguous(), A_before_dropout
        else:
            return V.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(
        self,
        queries,
        keys,
        values,
        attn_mask,
        exog_attn=None,
        attn_alpha=0.5,
        tau=None,
        delta=None,
    ):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            exog_attn,
            tau=tau,
            delta=delta,
            attn_alpha=attn_alpha,
        )
        out = out.view(B, L, -1)

        return self.out_projection(out), attn


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(
        self, x, exog_attn=None, attn_alpha=0.5, attn_mask=None, tau=None, delta=None
    ):
        new_x, attn = self.attention(
            x,
            x,
            x,
            exog_attn=exog_attn,
            attn_alpha=attn_alpha,
            attn_mask=attn_mask,
            tau=tau,
            delta=delta,
        )
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn


class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = (
            nn.ModuleList(conv_layers) if conv_layers is not None else None
        )
        self.norm = norm_layer

    def forward(
        self, x, attn_mask=None, tau=None, delta=None, exog_attns=None, attn_alpha=0.5
    ):
        # x [B, L, D]
        exog_attns = exog_attns or [None] * len(self.attn_layers)
        attns = []
        if self.conv_layers is not None:
            for i, (attn_layer, conv_layer, exog_attn) in enumerate(
                zip(self.attn_layers, self.conv_layers, exog_attns)
            ):
                delta = delta if i == 0 else None
                x, attn = attn_layer(
                    x,
                    exog_attn=exog_attn,
                    attn_alpha=attn_alpha,
                    attn_mask=attn_mask,
                    tau=tau,
                    delta=delta,
                )
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x, tau=tau, delta=None)
            attns.append(attn)
        else:
            for i, (attn_layer, exog_attn) in enumerate(
                zip(self.attn_layers, exog_attns)
            ):
                x, attn = attn_layer(
                    x,
                    exog_attn=exog_attn,
                    attn_alpha=attn_alpha,
                    attn_mask=attn_mask,
                    tau=tau,
                    delta=delta,
                )
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


class ExogProjector(nn.Module):
    def __init__(self, input_dim, target_dim, d_model, pred_len):
        super().__init__()
        self.feature_proj = nn.Linear(input_dim, target_dim)
        self.sequence_proj = nn.Linear(d_model, pred_len)

    def forward(self, x):  # x: [B, L, input_dim]
        x = self.feature_proj(x)  # [B, L, series_dim]
        x = x.transpose(1, 2)  # [B, series_dim, L]
        x = self.sequence_proj(x)  # [B, pred_len, L]
        x = x.transpose(1, 2)  # [B, L, pred_len]
        return x


class DataEmbedding(nn.Module):
    def __init__(self, seq_len, dim, d_model, dropout=0.1):
        super(DataEmbedding, self).__init__()
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.global_embedding = CompressAndProject(dim, seq_len, d_model // 4)
        self.projector = nn.Linear(d_model + d_model // 4, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        B, T, D = x.shape
        global_embedding = (
            self.global_embedding(x).unsqueeze(1).expand(-1, D, -1)
        )  # [Batch Variate d_model]
        x = x.permute(0, 2, 1)  # [Batch Variate Time]
        x = self.value_embedding(x)  # [Batch Variate d_model]
        x = torch.cat([x, global_embedding], dim=2)
        x = self.projector(x)  # [Batch Variate d_model]
        return self.dropout(x)


class CovCausalityEncoder(nn.Module):
    def __init__(
        self,
        enc_in,
        seq_len,
        pred_len,
        series_dim,
        d_model,
        d_ff,
        n_heads,
        e_layers,
        dropout,
        factor,
        activation,
        criterion,
    ):
        super(CovCausalityEncoder, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.series_dim = series_dim
        self.enc_in = enc_in
        self.exog_dim = enc_in - series_dim

        self.criterion = criterion
        # Embedding
        # self.history_enc_embedding = DataEmbedding_inverted(seq_len, d_model, dropout)
        # self.future_enc_embedding = DataEmbedding_inverted(pred_len, d_model, dropout)

        self.history_enc_embedding = DataEmbedding(
            seq_len, self.exog_dim, d_model, dropout
        )
        self.future_enc_embedding = DataEmbedding(
            pred_len, self.exog_dim, d_model, dropout
        )

        # Encoder
        self.future_encoder = self._build_encoder(
            d_model=d_model,
            d_ff=d_ff,
            n_heads=n_heads,
            dropout=dropout,
            activation=activation,
            output_attention=False,
            factor=factor,
            e_layers=e_layers,
        )
        self.history_encoder = self._build_encoder(
            d_model=d_model,
            d_ff=d_ff,
            n_heads=n_heads,
            dropout=dropout,
            activation=activation,
            output_attention=True,
            factor=factor,
            e_layers=e_layers,
        )

        self.history_exog_projector = CompressAndProject(
            self.exog_dim, self.seq_len, d_model
        )
        self.future_exog_projector = CompressAndProject(
            self.exog_dim, self.pred_len, d_model
        )
        # self.attn_alpha_raw = nn.Parameter(torch.tensor(-1.0))

        self.history_projection = ExogProjector(
            enc_in - series_dim, 1, d_model, seq_len
        )
        self.future_projection = ExogProjector(
            enc_in - series_dim, 1, d_model, pred_len
        )

    def forward(self, x, exog_future, use_exog=True):
        # Normalization from Non-stationary Transformer

        # TODO 尝试删除归一化反归一化
        exog_history = x[:, :, self.series_dim :]
        x_history = x[:, :, : self.series_dim]

        exog_history_means = exog_history.mean(1, keepdim=True).detach()
        exog_history_stdev = torch.sqrt(
            torch.var(exog_history, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()

        exog_history = self.sample_norm(
            exog_history, exog_history_means, exog_history_stdev
        )
        exog_future = self.sample_norm(
            exog_future, exog_history_means, exog_history_stdev
        )

        history_outs = []
        future_outs = []

        for i in range(self.series_dim):
            x_history_i = x_history[:, :, i].unsqueeze(-1)
            x_history_i_means = x_history_i.mean(1, keepdim=True).detach()
            x_history_i_stdev = torch.sqrt(
                torch.var(x_history_i, dim=1, keepdim=True, unbiased=False) + 1e-5
            ).detach()

            exog_history_i = self.sample_denorm(
                exog_history,
                x_history_i_means.repeat(1, 1, self.exog_dim),
                x_history_i_stdev.repeat(1, 1, self.exog_dim),
            )
            exog_future_i = self.sample_denorm(
                exog_future,
                x_history_i_means.repeat(1, 1, self.exog_dim),
                x_history_i_stdev.repeat(1, 1, self.exog_dim),
            )

            enc_exog_history_i = self.history_enc_embedding(exog_history_i)
            enc_exog_future_i = self.future_enc_embedding(exog_future_i)

            enc_history_out_i, _ = self.history_encoder(
                enc_exog_history_i, attn_mask=None
            )
            if use_exog:
                _, causality_attns_i = self.history_encoder(enc_exog_future_i)
            else:
                causality_attns_i = None

            history_exog_projection_i = self.history_exog_projector(exog_history_i)
            future_exog_projection_i = self.future_exog_projector(exog_future_i)
            attn_alpha_i = F.sigmoid(
                torch.einsum(
                    "bd,bd->b", history_exog_projection_i, future_exog_projection_i
                )
            ).view(-1, 1, 1, 1)

            enc_future_out_i, _ = self.future_encoder(
                enc_exog_future_i,
                exog_attns=causality_attns_i,
                attn_alpha=attn_alpha_i,
                attn_mask=None,
            )
            enc_history_out_i = enc_history_out_i.permute(0, 2, 1)
            enc_future_out_i = enc_future_out_i.permute(0, 2, 1)

            history_out_i = self.history_projection(enc_history_out_i)
            future_out_i = self.future_projection(enc_future_out_i)

            history_outs.append(history_out_i)
            future_outs.append(future_out_i)

        history_out = torch.cat(history_outs, dim=-1)
        future_out = torch.cat(future_outs, dim=-1)

        cov_causality_loss = self.criterion(history_out, x_history) if use_exog else 0
        # TODO qiu 反归一化方式
        return future_out, cov_causality_loss

    def _build_encoder(
        self,
        d_model,
        d_ff,
        n_heads,
        dropout,
        activation,
        output_attention,
        factor,
        e_layers,
    ):
        return Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            factor,
                            attention_dropout=dropout,
                            output_attention=output_attention,
                        ),
                        d_model,
                        n_heads,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for l in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model),
        )

    def sample_norm(self, x, means, stdev):  # TODO 改为batch级别
        x = x - means
        x /= stdev
        return x

    def sample_denorm(self, x, means, stdev):
        seq_len = x.shape[1]
        x = x * (stdev[:, 0, :].unsqueeze(1).repeat(1, seq_len, 1))
        x = x + (means[:, 0, :].unsqueeze(1).repeat(1, seq_len, 1))
        return x


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class TemporalCausalityEncoder(nn.Module):
    def __init__(
        self,
        enc_in,
        seq_len,
        pred_len,
        series_dim,
        patch_len,
        stride,
        d_model,
        d_ff,
        n_heads,
        e_layers,
        dropout,
        factor,
        activation,
        criterion,
    ):
        super(TemporalCausalityEncoder, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.series_dim = series_dim
        self.criterion = criterion
        padding = stride

        # self.patch_embedding = PatchEmbedding(
        #     d_model, patch_len, stride, padding, dropout
        # )

        self.exog_patch_embedding = PatchEmbedding(
            d_model, patch_len, stride, padding, dropout
        )
        self.x_patch_embedding = PatchEmbedding(
            d_model, patch_len, stride, padding, dropout
        )

        self.encoder_exg = self._build_encoder(
            d_model=d_model,
            d_ff=d_ff,
            n_heads=n_heads,
            dropout=dropout,
            activation=activation,
            output_attention=True,
            factor=factor,
            e_layers=e_layers,
        )
        self.encoder_x = self._build_encoder(
            d_model=d_model,
            d_ff=d_ff,
            n_heads=n_heads,
            dropout=dropout,
            activation=activation,
            output_attention=False,
            factor=factor,
            e_layers=e_layers,
        )

        self.x_projector = CompressAndProject(self.series_dim, self.seq_len, d_model)
        self.exog_projector = CompressAndProject(
            enc_in - series_dim, self.seq_len, d_model
        )

        # Prediction Head
        self.head_nf = d_model * int((seq_len - patch_len) / stride + 2)
        # self.head = FlattenHead(
        #     enc_in,
        #     self.head_nf,
        #     pred_len,
        #     head_dropout=dropout,
        # )

        self.exog_head = FlattenHead(
            enc_in,
            self.head_nf,
            pred_len,
            head_dropout=dropout,
        )
        self.x_head = FlattenHead(
            enc_in,
            self.head_nf,
            pred_len,
            head_dropout=dropout,
        )

    def forward(self, x, exog_future, use_exog=True):
        exog_history = x[:, :, self.series_dim :]
        x_history = x[:, :, : self.series_dim]

        _, _, EXOG_D = exog_history.shape
        B, L, X_D = x_history.shape

        exog_history_means = exog_history.mean(1, keepdim=True).detach()
        x_history_means = x_history.mean(1, keepdim=True).detach()

        exog_history_stdev = torch.sqrt(
            torch.var(exog_history, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()
        x_history_stdev = torch.sqrt(
            torch.var(x_history, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()

        exog_history = self.sample_norm(
            exog_history, exog_history_means, exog_history_stdev
        )
        x_history = self.sample_norm(x_history, x_history_means, x_history_stdev)

        exog_history = exog_history.permute(0, 2, 1)
        x_history = x_history.permute(0, 2, 1)

        # patch_exog, exog_vars = self.patch_embedding(exog_history)
        # patch_x, x_vars = self.patch_embedding(x_history)

        patch_exog, exog_vars = self.exog_patch_embedding(exog_history)
        patch_x, x_vars = self.x_patch_embedding(x_history)

        enc_exog_out, _ = self.encoder_exg(patch_exog)
        if use_exog:
            _, causality_attns = self.encoder_exg(patch_x)
        else:
            causality_attns = None

        exog_history = exog_history.permute(0, 2, 1)
        x_history = x_history.permute(0, 2, 1)

        exog_history_projection = self.exog_projector(
            exog_history
        )  # batch size, d_model TODO
        x_history_projection = self.x_projector(x_history)

        attn_alpha = F.sigmoid(
            torch.einsum("bd,bd->b", x_history_projection, exog_history_projection)
        ).view(-1, 1, 1, 1)
        # print("tc attn_alpha mean:", torch.mean(attn_alpha))
        enc_x_out, _ = self.encoder_x(
            patch_x,
            exog_attns=causality_attns,
            attn_alpha=attn_alpha.repeat(self.series_dim, 1, 1, 1),
        )

        enc_exog_out = torch.reshape(
            enc_exog_out,
            (-1, exog_vars, enc_exog_out.shape[-2], enc_exog_out.shape[-1]),
        ).permute(0, 1, 3, 2)
        enc_x_out = torch.reshape(
            enc_x_out, (-1, x_vars, enc_x_out.shape[-2], enc_x_out.shape[-1])
        ).permute(0, 1, 3, 2)

        # enc_out = torch.cat([enc_x_out, enc_exog_out], dim=1)
        # out = self.head(enc_out)
        # out = out.permute(0, 2, 1)
        #
        # exog_out = out[:, :, self.series_dim:]
        # x_out = out[:, :, :self.series_dim]

        exog_out = self.exog_head(enc_exog_out)
        x_out = self.x_head(enc_x_out)

        exog_out = exog_out.permute(0, 2, 1)
        x_out = x_out.permute(0, 2, 1)

        exog_out = self.sample_denorm(exog_out, exog_history_means, exog_history_stdev)
        x_out = self.sample_denorm(x_out, x_history_means, x_history_stdev)

        if use_exog and exog_future is not None:
            temporal_causality_loss = self.criterion(exog_out, exog_future)
        else:
            temporal_causality_loss = torch.tensor(0.0, device=exog_out.device)

        return x_out, exog_out, temporal_causality_loss

    def _build_encoder(
        self,
        d_model,
        d_ff,
        n_heads,
        dropout,
        activation,
        output_attention,
        factor,
        e_layers,
    ):
        return Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            factor,
                            attention_dropout=dropout,
                            output_attention=output_attention,
                        ),
                        d_model,
                        n_heads,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
        )

    def sample_norm(self, x, means, stdev):
        x = x - means
        x /= stdev
        return x

    def sample_denorm(self, x, means, stdev):
        seq_len = x.shape[1]
        x = x * (stdev[:, 0, :].unsqueeze(1).repeat(1, seq_len, 1))
        x = x + (means[:, 0, :].unsqueeze(1).repeat(1, seq_len, 1))
        return x


class DAGModel(nn.Module):
    def __init__(self, config):
        super(DAGModel, self).__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.patch_len = config.patch_len
        self.stride = config.stride
        self.use_c = config.use_c
        self.use_t = config.use_t
        self.use_c_exog = config.use_c_exog
        self.use_t_exog = config.use_t_exog
        self.alpha = config.alpha
        self.beta = config.beta
        self.series_dim = config.series_dim
        self.infer_use_future = config.infer_use_future
        assert self.use_c or self.use_t, "At least one of use_c or use_t must be True"

        self.temporal_encoder = TemporalCausalityEncoder(
            enc_in=config.enc_in,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            series_dim=config.series_dim,
            patch_len=self.patch_len,
            stride=self.stride,
            d_model=config.d_model,
            d_ff=config.d_ff,
            n_heads=config.n_heads,
            e_layers=config.e_layers,
            dropout=config.dropout,
            factor=config.factor,
            activation=config.activation,
            criterion=config.criterion,
        )

        self.cov_encoder = CovCausalityEncoder(
            enc_in=config.enc_in,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            series_dim=config.series_dim,
            d_model=config.d_model,
            d_ff=config.d_ff,
            n_heads=config.n_heads,
            e_layers=config.e_layers,
            dropout=config.dropout,
            factor=config.factor,
            activation=config.activation,
            criterion=config.criterion,
        )

        # self.history_x_projector = CompressAndProject(self.series_dim, self.seq_len, config.d_model)
        # self.future_exog_projector = CompressAndProject(config.enc_in - self.series_dim, self.pred_len, config.d_model)

    def forward(self, input, exog_future):
        # input: [batch_size, seq_len, n_vars]
        temporal_causality_loss = 0
        cov_causality_loss = 0

        if not self.training and not self.infer_use_future:
            if self.use_t:
                t_output, t_exog_output, temporal_causality_loss = (
                    self.temporal_encoder(input, None, self.use_t_exog)
                )
            if self.use_c:
                c_output, cov_causality_loss = self.cov_encoder(
                    input, t_exog_output, self.use_c_exog
                )

            output = self.alpha * t_output + (1 - self.alpha) * c_output
            return output, 0
        else:
            if self.use_t:
                t_output, _, temporal_causality_loss = self.temporal_encoder(
                    input, exog_future, self.use_t_exog
                )
            if self.use_c:
                c_output, cov_causality_loss = self.cov_encoder(
                    input, exog_future, self.use_c_exog
                )

            output = self.alpha * t_output + (1 - self.alpha) * c_output
            causality_loss = self.beta * (temporal_causality_loss + cov_causality_loss)

            return output, causality_loss
