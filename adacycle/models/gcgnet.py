"""Pinned gcgnet implementation; historical modules consolidated without changing computations."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from .layers import PositionalEmbedding


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, dropout):
        super(PatchEmbedding, self).__init__()
        self.patch_len = patch_len
        self.stride = stride

        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        _, n_vars, input_len = x.shape
        remainder = (input_len - self.patch_len) % self.stride
        pad_right = (self.stride - remainder) % self.stride

        if pad_right > 0:
            x = F.pad(x, (0, pad_right), mode="replicate")

        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars


class VAE(nn.Module):
    def __init__(self, input_len, output_len, d_model, d_ff, latent_dim=None):
        super(VAE, self).__init__()
        if latent_dim is None:
            latent_dim = d_model // 2
        self.encoder = nn.Sequential(
            nn.Linear(input_len, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model), nn.ReLU()
        )
        self.fc_mu = nn.Linear(d_model, latent_dim)
        self.fc_logvar = nn.Linear(d_model, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, output_len),
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)  # 从 N(0,1) 采样
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        z = self.reparameterize(mu, logvar)

        recon_x = self.decoder(z)

        return recon_x, mu, logvar


class mask_moe(nn.Module):
    def __init__(self, n_vars, patch_num, top_p=0.5, num_experts=3):
        super().__init__()
        self.num_experts = num_experts
        self.n_vars = n_vars
        self.patch_num = patch_num

        self.gate = nn.Linear(self.patch_num, num_experts, bias=False)
        self.noise = nn.Linear(self.patch_num, num_experts, bias=False)
        self.noisy_gating = True
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(2)
        self.top_p = top_p
        # Fixed topology: create once; .to(device) moves it with the model.
        # Non-persistent buffers preserve the original checkpoint contract.
        index = torch.arange(patch_num)
        row, col = index[:, None], index[None, :]
        patches_per_var = patch_num // n_vars
        spatial = (
            (col % patches_per_var == row % patches_per_var) & (col != row)
        ).float()
        temporal = (col // patches_per_var == row // patches_per_var).float()
        self.register_buffer(
            "_fixed_masks",
            torch.stack((spatial, temporal, 1 - spatial - temporal), dim=1),
            persistent=False,
        )
        self.register_buffer(
            "_identity", torch.eye(patch_num)[None, None], persistent=False
        )

    def cv_squared(self, x):
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def cross_entropy(self, x):
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return -torch.mul(x, torch.log(x + eps)).sum(dim=1).mean()

    def noisy_top_k_gating(self, x, is_training, noise_epsilon=1e-2):
        clean_logits = self.gate(x)
        if self.noisy_gating and is_training:
            raw_noise = self.noise(x)
            noise_stddev = self.softplus(raw_noise) + noise_epsilon
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits
        else:
            logits = clean_logits

        # Convert logits to probabilities
        logits = self.softmax(logits)
        loss_dynamic = self.cross_entropy(logits)

        sorted_probs, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = cumulative_probs > self.top_p

        threshold_indices = mask.long().argmax(dim=-1)
        threshold_mask = torch.nn.functional.one_hot(
            threshold_indices, num_classes=sorted_indices.size(-1)
        ).bool()
        mask = mask & ~threshold_mask

        # Same inverse permutation without nonzero's dynamic CUDA indexing.
        top_p_mask = torch.zeros_like(mask).scatter_(-1, sorted_indices, ~mask)

        sorted_probs = torch.where(mask, 0.0, sorted_probs)
        loss_importance = self.cv_squared(sorted_probs.sum(0))
        lambda_2 = 0.1
        loss = loss_importance + lambda_2 * loss_dynamic

        return top_p_mask, loss

    def forward(self, x, masks=None, is_training=None):
        # x [B, H, L, L]
        B, H, L, _ = x.shape

        if L != self.patch_num:
            raise ValueError("Graph node count differs from configured topology")
        mask_base = self._identity
        if self.top_p == 0.0:
            return mask_base, 0.0

        x = x.reshape(B * H, L, L)
        gates, loss = self.noisy_top_k_gating(x, is_training)
        gates = gates.reshape(B, H, L, -1).float()
        # [B, H, L, 3]

        if masks is None:
            masks = self._fixed_masks

        mask = torch.einsum("bhli,lid->bhld", gates, masks) + mask_base

        return mask, loss


def mask_topk(x, alpha=0.5, largest=False):
    # B, L = x.shape[0], x.shape[-1]
    # x: [B, H, L, L]
    k = int(alpha * x.shape[-1])
    _, topk_indices = torch.topk(x, k, dim=-1, largest=largest)
    mask = torch.ones_like(x, dtype=torch.float32)
    mask.scatter_(-1, topk_indices, 0)  # 1 is topk
    return mask  # [B, H, L, L]


class Sparsifier(nn.Module):
    def __init__(self, n_vars, patch_num, top_p=0.5, num_experts=3):
        super().__init__()

        self.mask_moe = mask_moe(n_vars, patch_num, top_p, num_experts)

    def forward(self, adj, is_training, alpha=0.5, masks=None):
        adj = F.gelu(adj)
        adj = adj * mask_topk(adj, alpha)  # KNN
        mask, loss = self.mask_moe(adj, masks, is_training)
        adj = adj * mask
        return adj, loss


class GraphLearner(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.proj_1 = nn.Linear(d_model, d_model)
        self.proj_2 = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, P_NUM, _ = x.shape
        proj_1_x = self.proj_1(x).view(B, P_NUM, self.n_heads, -1).permute(0, 2, 1, 3)
        proj_2_x = self.proj_2(x).view(B, P_NUM, self.n_heads, -1).permute(0, 2, 1, 3)
        adj = F.gelu(torch.einsum("bhid,bhjd->bhij", proj_1_x, proj_2_x)).contiguous()
        adj = 0.5 * (adj + adj.transpose(-1, -2))
        return adj


class GCN(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.n_heads = n_heads

    def forward(self, adj, x):
        # adj [B, H, L, L]
        B, L, D = x.shape
        x = self.proj(x).view(B, L, self.n_heads, -1)  # [B, L, H, D_]
        adj = F.normalize(adj, p=1, dim=-1)
        x = torch.einsum("bhij,bjhd->bihd", adj, x).contiguous()  # [B, L, H, D_]
        x = x.view(B, L, -1)
        return x


class GraphVAE(nn.Module):
    def __init__(self, d_model, d_ff, max_num_nodes):
        super(GraphVAE, self).__init__()

        output_dim = max_num_nodes * (max_num_nodes + 1) // 2
        self.vae = VAE(max_num_nodes * max_num_nodes, output_dim, d_model, d_ff)

        self.max_num_nodes = max_num_nodes
        self.register_buffer(
            "_triu_indices",
            torch.triu_indices(max_num_nodes, max_num_nodes),
            persistent=False,
        )
        self.register_buffer(
            "_diag_indices", torch.arange(max_num_nodes), persistent=False
        )

    def recover_adj_lower(self, batch_out):
        batch_size = batch_out.size(0)
        device = batch_out.device
        adj_batch = torch.zeros(
            batch_size, self.max_num_nodes, self.max_num_nodes, device=device
        )
        triu_indices = self._triu_indices
        adj_batch[:, triu_indices[0], triu_indices[1]] = batch_out

        return adj_batch

    def recover_full_adj_from_lower(self, lower_batch):
        diag = torch.diagonal(lower_batch, dim1=1, dim2=2)  # [batch_size, N]
        diag_matrix = torch.zeros_like(lower_batch)
        diag_matrix[:, self._diag_indices, self._diag_indices] = diag
        lower_transpose = lower_batch.transpose(1, 2)
        full_adj = lower_batch + lower_transpose - diag_matrix
        return full_adj

    def forward(self, input_features):
        graph_h = input_features.view(-1, self.max_num_nodes * self.max_num_nodes)
        out, mu, logvar = self.vae(graph_h)
        recon_adj_lower = self.recover_adj_lower(out)
        recon_adj_tensor = self.recover_full_adj_from_lower(recon_adj_lower)
        return recon_adj_tensor, mu, logvar


class GraphDiscriminator(nn.Module):
    def __init__(self, nodes_num, d_model, d_ff, n_heads, rank):
        super(GraphDiscriminator, self).__init__()
        self.nodes_num = nodes_num
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.rank = rank

        self.graph_learner = GraphLearner(self.d_model, self.n_heads)
        self.graph_vae = GraphVAE(self.d_model, self.d_ff, self.nodes_num)

    def forward(self, x):
        # x: [B, Patch num, d_model]
        adj = self.graph_learner(x)
        adj = adj.view(-1, self.nodes_num, self.nodes_num)
        adj, mu, logvar = self.graph_vae(adj)
        adj = adj.view(-1, self.n_heads, self.nodes_num, self.nodes_num)
        return adj, mu, logvar


class GCNStack(nn.Module):
    def __init__(self, d_model, n_heads, e_layers=2, dropout=0):
        super().__init__()
        self.layers = nn.ModuleList([GCN(d_model, n_heads) for _ in range(e_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, adj, x):
        for i, layer in enumerate(self.layers):
            x = layer(adj, x)
            if i < len(self.layers) - 1:  # 最后一层不激活不dropout
                x = F.relu(x)
                x = self.dropout(x)
        return x


class FlattenHead(nn.Module):
    def __init__(self, n_vars, endo_num, nf, d_ff, target_window, head_dropout=0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(n_vars, endo_num)
        self.mlp = nn.Sequential(
            nn.Linear(nf, d_ff),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(d_ff, target_window),
        )
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [B, nvars, patch_num, d_model]
        x = x.permute(0, 3, 2, 1)
        x = self.linear(x)
        x = x.permute(0, 3, 2, 1)
        x = self.flatten(x)
        x = self.mlp(x)
        x = self.dropout(x)
        return x


class GCGNetModel(nn.Module):
    def __init__(self, config):
        super(GCGNetModel, self).__init__()
        self.var_num = config.enc_in
        self.endo_num = config.series_dim
        self.exog_num = config.enc_in - config.series_dim

        self.patch_len = config.patch_len
        self.input_patch_num = config.seq_len // config.patch_len
        self.input_len = config.patch_len * self.input_patch_num

        self.pred_len = config.pred_len
        self.pred_patch_num = math.ceil(config.pred_len / config.patch_len)

        self.d_model = config.d_model
        self.d_ff = config.d_ff
        self.rank = config.rank
        self.e_layers = config.e_layers
        self.n_heads = config.n_heads

        self.dropout = config.dropout
        self.use_norm = config.use_norm
        self.use_future_exog = config.use_future_exog

        self.graph_criterion = nn.L1Loss()

        self.patch_embedding = PatchEmbedding(
            d_model=self.d_model,
            patch_len=self.patch_len,
            stride=self.patch_len,
            dropout=self.dropout,
        )
        self.vae = VAE(
            input_len=self.d_model * self.input_patch_num,
            output_len=self.pred_len,
            d_model=self.d_model,
            d_ff=self.d_ff,
        )

        self.graph_discriminator = GraphDiscriminator(
            d_model=self.d_model,
            d_ff=self.d_ff,
            n_heads=self.n_heads,
            nodes_num=self.var_num * (self.input_patch_num + self.pred_patch_num),
            rank=self.rank,
        )

        self.sparsifier = Sparsifier(
            n_vars=self.var_num,
            patch_num=self.var_num * (self.input_patch_num + self.pred_patch_num),
        )

        self.gcn = GCNStack(
            d_model=self.d_model,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            dropout=self.dropout,
        )

        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_ff),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_ff, self.d_model),
        )

        self.head = FlattenHead(
            n_vars=self.var_num,
            endo_num=self.endo_num,
            d_ff=self.d_ff,
            nf=self.d_model * (self.input_patch_num + self.pred_patch_num),
            target_window=self.pred_len,
            head_dropout=self.dropout,
        )

        self.graph_loss_list = []

    def forward(self, history, exog_future, endo_future=None):
        endo_history = history[:, -self.input_len :, : self.endo_num]
        exog_history = history[:, -self.input_len :, self.endo_num :]
        exog_future = exog_future[:, : self.pred_len, :]
        if self.training:
            if endo_future is None:
                raise ValueError(
                    "endo_future is required only for the training graph loss"
                )
            endo_future = endo_future[:, : self.pred_len, :]
        elif endo_future is not None:
            raise ValueError("Evaluation must not receive future load labels")

        if self.use_norm:
            # Normalization from Non-stationary Transformer
            endo_means = endo_history.mean(1, keepdim=True).detach()
            endo_stdev = torch.sqrt(
                torch.var(endo_history, dim=1, keepdim=True, unbiased=False) + 1e-5
            ).detach()
            if self.use_future_exog:
                exog = torch.cat([exog_history, exog_future], dim=1)
            else:
                exog = exog_history
            exog_means = exog.mean(1, keepdim=True).detach()
            exog_stdev = torch.sqrt(
                torch.var(exog, dim=1, keepdim=True, unbiased=False) + 1e-5
            ).detach()

            endo_history = self.sample_norm(endo_history, endo_means, endo_stdev)
            if self.training:
                endo_future = self.sample_norm(endo_future, endo_means, endo_stdev)

            exog_history = self.sample_norm(exog_history, exog_means, exog_stdev)
            exog_future = self.sample_norm(exog_future, exog_means, exog_stdev)

        history = torch.cat([endo_history, exog_history], dim=-1)[
            :, -self.input_len :, :
        ]  # [batch, input_len, var_num]
        history = history.permute(0, 2, 1)  # [batch, var_num, input_len]

        patch_history, _ = self.patch_embedding(history)
        patch_history = patch_history.reshape(
            -1, self.var_num, self.input_patch_num * self.d_model
        )
        predict_future, mu, logvar = self.vae(patch_history)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        predict_endo_future = predict_future[:, : self.endo_num, :].permute(0, 2, 1)

        if self.use_future_exog:
            mix_future = torch.cat([predict_endo_future, exog_future], dim=-1).permute(
                0, 2, 1
            )
            predict_full_sequence = torch.cat([history, mix_future], dim=-1)
        else:
            predict_full_sequence = torch.cat([history, predict_future], dim=-1)

        patch_predict_full_sequence, _ = self.patch_embedding(predict_full_sequence)
        patch_predict_full_sequence = patch_predict_full_sequence.reshape(
            -1,
            self.var_num * (self.input_patch_num + self.pred_patch_num),
            self.d_model,
        )
        predict_adj, mu, logvar = self.graph_discriminator(patch_predict_full_sequence)
        graph_kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        graph_loss = 0
        if self.training:
            # The original alignment target is detached; preserve draws, skip its tape.
            with torch.no_grad():
                target_future = torch.cat([endo_future, exog_future], dim=-1).permute(
                    0, 2, 1
                )
                target_full_sequence = torch.cat([history, target_future], dim=-1)

                patch_target_full_sequence, _ = self.patch_embedding(
                    target_full_sequence
                )
                patch_target_full_sequence = patch_target_full_sequence.reshape(
                    -1,
                    self.var_num * (self.input_patch_num + self.pred_patch_num),
                    self.d_model,
                )
                target_adj, _, _ = self.graph_discriminator(patch_target_full_sequence)
            graph_loss = self.graph_criterion(predict_adj, target_adj.detach())

        predict_adj, moe_loss = self.sparsifier(predict_adj, is_training=self.training)
        patch_full_enc = self.gcn(predict_adj, patch_predict_full_sequence)
        patch_full_enc = patch_full_enc.reshape(
            -1, self.var_num, self.input_patch_num + self.pred_patch_num, self.d_model
        )
        patch_endo_enc = patch_full_enc[:, :, :, :]

        endo_target_dec = self.head(patch_endo_enc).permute(0, 2, 1)
        if self.use_norm:
            endo_target_dec = self.sample_denorm(
                endo_target_dec, endo_means, endo_stdev
            )

        return endo_target_dec, graph_loss + moe_loss + kl_loss + graph_kl_loss

    def sample_norm(self, x, means, stdev):
        x = x - means
        x /= stdev
        return x

    def sample_denorm(self, x, means, stdev):
        seq_len = x.shape[1]
        x = x * (stdev[:, 0, :].unsqueeze(1).repeat(1, seq_len, 1))
        x = x + (means[:, 0, :].unsqueeze(1).repeat(1, seq_len, 1))
        return x
