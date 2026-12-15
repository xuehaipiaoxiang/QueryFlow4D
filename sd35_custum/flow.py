"""Source-conditioned soft-mask window Flow with 3D RoPE, relative time, 4x FFN and dual CLIP."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .mmditx import TimestepEmbedder
from .other_impls import Mlp, attention


def rotary_4d(x: torch.Tensor, xyz: torch.Tensor, heads: int, rel_time: torch.Tensor | None = None) -> torch.Tensor:
    """Apply 3D spatial RoPE (up to 60 dims) + 1D temporal RoPE (remaining 4 dims) per head."""
    batch, tokens, dim = x.shape
    head_dim = dim // heads
    pairs = min(10, head_dim // 6)
    spatial_width = pairs * 6
    values = x.reshape(batch, tokens, heads, head_dim)
    spatial = values[..., :spatial_width].float().reshape(batch, tokens, heads, 3, pairs, 2)
    freqs_xyz = torch.logspace(0, 3, pairs, base=2, device=x.device) * torch.pi
    angles_xyz = xyz.float()[:, :, None, :, None] * freqs_xyz
    c_xyz, s_xyz = angles_xyz.cos(), angles_xyz.sin()
    a, b = spatial.unbind(-1)
    spatial = torch.stack([a * c_xyz - b * s_xyz, a * s_xyz + b * c_xyz], dim=-1).flatten(-3).to(x.dtype)

    rem = head_dim - spatial_width
    if rel_time is not None and rem >= 2:
        t_pairs = rem // 2
        t_width = t_pairs * 2
        temporal = values[..., spatial_width:spatial_width + t_width].float().reshape(batch, tokens, heads, t_pairs, 2)
        freqs_t = torch.logspace(0, 2, t_pairs, base=2, device=x.device) * torch.pi
        angles_t = rel_time.float()[:, :, None, None] * freqs_t
        c_t, s_t = angles_t.cos(), angles_t.sin()
        ta, tb = temporal.unbind(-1)
        temporal = torch.stack([ta * c_t - tb * s_t, ta * s_t + tb * c_t], dim=-1).flatten(-2).to(x.dtype)
        return torch.cat([spatial, temporal, values[..., spatial_width + t_width:]], dim=-1).reshape(batch, tokens, dim)
    return torch.cat([spatial, values[..., spatial_width:]], dim=-1).reshape(batch, tokens, dim)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, context_dim: int | None = None):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim if context_dim is None else context_dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, query, context, query_centers=None, context_centers=None, query_times=None, context_times=None):
        q = self.q_proj(query)
        k, v = self.kv_proj(context).chunk(2, dim=-1)
        if query_centers is not None:
            q = rotary_4d(q, query_centers, self.heads, query_times)
            k = rotary_4d(k, context_centers, self.heads, context_times)
        return self.out(attention(q, k, v, self.heads))


class EditBlock(nn.Module):
    """Frame S→S/D→all, window S↔S/D↔D, dual-CLIP text cross-attention, and 4x FFN."""
    def __init__(self, dim: int, heads: int, mlp_ratio: int = 4, text_dim: int = 2048):
        super().__init__()
        self.frame_norm = nn.LayerNorm(dim)
        self.global_norm = nn.LayerNorm(dim)
        self.text_norm = nn.LayerNorm(dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.frame_attention = Attention(dim, heads)
        self.global_attention = Attention(dim, heads)
        self.text_attention = Attention(dim, heads, text_dim)
        self.mlp = Mlp(dim, int(mlp_ratio * dim), dim, act_layer=F.gelu)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 12 * dim))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, text, condition, centers, n_static: int, rel_times: torch.Tensor | None = None):
        batch, frames, tokens, dim = x.shape
        cond = condition.flatten(0, 1)  # [B*T, N, dim]
        fs, fc, fg, gs, gc, gg, ts, tc, tg, ms, mc, mg = self.adaLN_modulation(cond).chunk(12, dim=-1)
        xyz = centers.flatten(0, 1)

        h = self.frame_norm(x).flatten(0, 1) * (1.0 + fc) + fs
        update = torch.cat([
            self.frame_attention(h[:, :n_static], h[:, :n_static], xyz[:, :n_static], xyz[:, :n_static]),
            self.frame_attention(h[:, n_static:], h, xyz[:, n_static:], xyz),
        ], dim=1)
        x = x + (fg * update).reshape_as(x)

        h = (self.global_norm(x).flatten(0, 1) * (1.0 + gc) + gs).reshape_as(x)
        static = h[:, :, :n_static].flatten(1, 2)
        dynamic = h[:, :, n_static:].flatten(1, 2)
        static_xyz = centers[:, :, :n_static].flatten(1, 2)
        dynamic_xyz = centers[:, :, n_static:].flatten(1, 2)
        if rel_times is not None:
            static_t = rel_times[:, :, None].expand(batch, frames, n_static).flatten(1, 2)
            dynamic_t = rel_times[:, :, None].expand(batch, frames, tokens - n_static).flatten(1, 2)
        else:
            static_t = dynamic_t = None
        update = torch.cat([
            self.global_attention(static, static, static_xyz, static_xyz, static_t, static_t).reshape(batch, frames, n_static, dim),
            self.global_attention(dynamic, dynamic, dynamic_xyz, dynamic_xyz, dynamic_t, dynamic_t).reshape(batch, frames, tokens - n_static, dim),
        ], dim=2)
        x = x + gg.reshape_as(x) * update

        h = self.text_norm(x).flatten(0, 1) * (1.0 + tc) + ts
        words = text[:, None].expand(-1, frames, -1, -1).flatten(0, 1)
        x = x + (tg * self.text_attention(h, words)).reshape_as(x)

        h = self.mlp_norm(x).flatten(0, 1) * (1.0 + mc) + ms
        return x + (mg * self.mlp(h)).reshape_as(x)


class FlowModel(nn.Module):
    def __init__(self, depth: int = 6, dim: int = 1024, heads: int = 16, mlp_ratio: int = 4, text_dim: int = 2048, gs_stat_dim: int = 22):
        super().__init__()
        self.time_embedder = TimestepEmbedder(dim)
        self.frame_embedder = TimestepEmbedder(dim)
        self.text_embedder = nn.Sequential(nn.Linear(text_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.gs_cond_embedder = nn.Sequential(
            nn.LayerNorm(gs_stat_dim),
            nn.Linear(gs_stat_dim, dim // 4),
            nn.SiLU(),
            nn.Linear(dim // 4, dim),
        )
        nn.init.zeros_(self.gs_cond_embedder[-1].weight)
        nn.init.zeros_(self.gs_cond_embedder[-1].bias)
        self.type_embedding = nn.Parameter(torch.zeros(2, 1, dim))
        self.blocks = nn.ModuleList([EditBlock(dim, heads, mlp_ratio=mlp_ratio, text_dim=text_dim) for _ in range(depth)])
        self.velocity_head = nn.Linear(dim, dim)
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)
        self.mask_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 4),
            nn.SiLU(),
            nn.Linear(dim // 4, 1),
        )
        nn.init.zeros_(self.mask_head[-1].weight)
        nn.init.constant_(self.mask_head[-1].bias, 0.5)
        self.source_proj = nn.Linear(2 * dim, dim)
        with torch.no_grad():
            self.source_proj.weight.zero_()
            self.source_proj.weight[:, :dim].copy_(torch.eye(dim))
            self.source_proj.bias.zero_()
        self.gradient_checkpointing = False

    def forward(self, static, dynamic, text, pooled_text, t, frame_times, centers, source_static, source_dynamic, gs_stats=None):
        rel_times = frame_times - frame_times.amin(dim=1, keepdim=True)
        batch, frames, n_static, dim = static.shape
        n_dynamic = dynamic.shape[2]
        types = torch.cat([
            self.type_embedding[0].expand(n_static, -1),
            self.type_embedding[1].expand(n_dynamic, -1),
        ], dim=0)
        x = torch.cat([static, dynamic], dim=2)
        source = torch.cat([source_static, source_dynamic], dim=2)
        x = self.source_proj(torch.cat([x, source], dim=-1)) + types
        frame_cond = (
            self.time_embedder(t, dtype=x.dtype)[:, None]
            + self.frame_embedder(rel_times.flatten(), dtype=x.dtype).reshape(batch, frames, dim)
            + self.text_embedder(pooled_text)[:, None]
        )
        if gs_stats is not None:
            condition = frame_cond[:, :, None, :] + self.gs_cond_embedder(gs_stats.to(x.dtype))
        else:
            condition = frame_cond[:, :, None, :].expand(-1, -1, n_static + n_dynamic, -1)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, text, condition, centers, n_static, rel_times, use_reentrant=False)
            else:
                x = block(x, text, condition, centers, n_static, rel_times)
        mask_logits = self.mask_head(x)
        velocity = torch.sigmoid(mask_logits) * self.velocity_head(x)
        return velocity[:, :, :n_static], velocity[:, :, n_static:], mask_logits
