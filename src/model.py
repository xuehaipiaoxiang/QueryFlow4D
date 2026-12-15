"""TokenGS encode → soft-masked 3-step Euler flow edit → Gaussian render."""

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import yaml

from datapipeline.scripts.dataset import ScenePair, select_frames
from sd35_custum.flow import FlowModel
from sd35_custum.textencoder import ClipLG
from .decoder import TokenGSDecoder
from .encoder import SceneTokens, TokenGSEncoder


@dataclass
class FlowConfig:
    depth: int = 6
    dim: int = 1024
    heads: int = 16
    mlp_ratio: int = 4
    text_dim: int = 2048
    euler_steps: int = 3
    image_l1_weight: float = 1.0
    image_lpips_weight: float = 0.25
    image_dssim_weight: float = 0.2
    image_change_weight: float = 1.0
    image_change_threshold: float = 0.05
    mask_loss_weight: float = 0.2
    gs_primitive_weight: float = 0.1
    motion_loss_weight: float = 0.1
    motion_mask_weight: float = 0.1
    infer_window_size: int = 8
    infer_window_stride: int = 4

    @classmethod
    def load(cls, path: str) -> "FlowConfig":
        with open(path, encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        aliases = {"block_depth": "depth", "hidden_dim": "dim", "attention_multihead": "heads"}
        mapped = {aliases.get(k, k): v for k, v in data.items()}
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in mapped.items() if k in valid})


@dataclass
class TokenStats:
    s_mean: torch.Tensor
    s_std: torch.Tensor
    d_mean: torch.Tensor
    d_std: torch.Tensor


@dataclass
class PreparedPair:
    source: SceneTokens
    target: SceneTokens | None


@dataclass
class PreparedWindow:
    pairs: list[PreparedPair]
    static: torch.Tensor
    dynamic: torch.Tensor
    centers: torch.Tensor
    times: torch.Tensor
    text: torch.Tensor
    pooled_text: torch.Tensor
    stats: TokenStats
    token_change_mask: torch.Tensor | None = None
    gs_stats: torch.Tensor | None = None


class QueryFlow4D(nn.Module):
    def __init__(self, tokengs_checkpoint: str, clip_checkpoint: str, clip_g_checkpoint: str, config: FlowConfig):
        super().__init__()
        self.config = config
        self.encoder = TokenGSEncoder(tokengs_checkpoint)
        self.decoder = TokenGSDecoder(self.encoder.model)
        self.clip = ClipLG(clip_checkpoint, clip_g_checkpoint)
        self.config.text_dim = self.clip.output_dim
        self.flow = FlowModel(
            depth=config.depth, dim=config.dim, heads=config.heads,
            mlp_ratio=config.mlp_ratio, text_dim=self.config.text_dim,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.model.eval()
        return self

    @classmethod
    def from_config(cls, editor_config: str, tokengs_checkpoint: str, clip_checkpoint: str, clip_g_checkpoint: str):
        return cls(tokengs_checkpoint, clip_checkpoint, clip_g_checkpoint, FlowConfig.load(editor_config))

    @classmethod
    def from_checkpoint(cls, path: str, tokengs_checkpoint: str, clip_checkpoint: str, clip_g_checkpoint: str):
        state = torch.load(path, map_location="cpu", weights_only=True)
        valid = {f.name for f in fields(FlowConfig)}
        cfg = FlowConfig(**{k: v for k, v in state["config"].items() if k in valid})
        model = cls(tokengs_checkpoint, clip_checkpoint, clip_g_checkpoint, cfg)
        model.flow.load_state_dict(state["flow"])
        return model

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "architecture": "queryflow4d_softmask_v2",
            "config": asdict(self.config),
            "flow": self.flow.state_dict(),
        }, path)

    def encode_prompt(self, prompt: str):
        text, pooled = self.clip.encode(prompt)
        device = self.flow.type_embedding.device
        return text.to(device), pooled.to(device)

    @torch.no_grad()
    def prepare_window(self, pair: ScenePair, prompt: str | None = None, load_target: bool = True) -> PreparedWindow:
        source = self.encoder.encode(pair, "source")
        target = self.encoder.encode(pair, "target") if load_target else [None] * len(source)
        per_token = self.encoder.model.opt.dec_patch_size ** 2
        source_gs = [self.decoder.decode(item) for item in source]
        centers = torch.stack([query_centers(gs, per_token) for gs in source_gs], dim=1)
        pairs = []
        for idx, (src, tgt) in enumerate(zip(source, target)):
            if load_target:
                target_xyz = query_centers(self.decoder.decode(tgt), per_token)
                n_static = src.static.shape[1]
                match_s = hungarian_match(centers[:, idx, :n_static], target_xyz[:, :n_static])
                match_d = hungarian_match(centers[:, idx, n_static:], target_xyz[:, n_static:])
                tgt = replace(
                    tgt,
                    static=tgt.static.gather(1, match_s[..., None].expand_as(tgt.static)),
                    dynamic=tgt.dynamic.gather(1, match_d[..., None].expand_as(tgt.dynamic)),
                )
            pairs.append(PreparedPair(src, tgt))
        static = torch.stack([item.static for item in source], dim=1)
        dynamic = torch.stack([item.dynamic for item in source], dim=1)
        stats = TokenStats(*channel_stats(static.flatten(1, 2)), *channel_stats(dynamic.flatten(1, 2)))
        norm_s = (static - stats.s_mean[:, None]) / stats.s_std[:, None]
        norm_d = (dynamic - stats.d_mean[:, None]) / stats.d_std[:, None]
        token_mask = compute_token_change_masks(pairs, centers, self.config.image_change_threshold) if load_target else None
        times = static.new_tensor([self.encoder.normalized_time(pair, f) for f in pair.frames])[None].expand(static.shape[0], -1)
        text, pooled = self.encode_prompt(pair.instruction if prompt is None else prompt)
        gs_stats = compute_gs_spatial_stats(source_gs, norm_s, norm_d, centers, per_token)
        return PreparedWindow(pairs, norm_s, norm_d, centers, times, text, pooled, stats, token_mask, gs_stats)

    def loss(self, window: PreparedWindow) -> torch.Tensor:
        steps = self.config.euler_steps
        cur_s, cur_d = window.static, window.dynamic
        mask_losses = []
        last_mask_probs = None
        for step in range(steps):
            t = cur_s.new_full((cur_s.shape[0],), step / steps)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v_s, v_d, mask_logits = self.flow(
                    cur_s, cur_d, window.text, window.pooled_text, t, window.times, window.centers,
                    window.static, window.dynamic, window.gs_stats,
                )
            mask_losses.append(mask_bce_dice_loss(mask_logits.float(), window.token_change_mask))
            last_mask_probs = torch.sigmoid(mask_logits.float())
            cur_s = cur_s + v_s.float() / steps
            cur_d = cur_d + v_d.float() / steps

        stats = window.stats
        static = cur_s * stats.s_std[:, None] + stats.s_mean[:, None]
        dynamic = cur_d * stats.d_std[:, None] + stats.d_mean[:, None]
        frame_losses = [
            checkpoint(self.frame_loss, item, static[:, i], dynamic[:, i], use_reentrant=False)
            for i, item in enumerate(window.pairs)
        ]
        total = torch.stack(frame_losses).mean() + self.config.mask_loss_weight * torch.stack(mask_losses).mean()
        if self.config.motion_loss_weight > 0 or self.config.motion_mask_weight > 0:
            n_static = cur_s.shape[2]
            d_delta, d_mask = motion_temporal_loss(
                window.dynamic, cur_d, last_mask_probs[:, :, n_static:], window.centers[:, :, n_static:],
                sigma_pos=0.35, max_dist=0.80,
            )
            s_delta, s_mask = motion_temporal_loss(
                window.static, cur_s, last_mask_probs[:, :, :n_static], window.centers[:, :, :n_static],
                sigma_pos=0.15, max_dist=0.35,
            )
            total = (
                total
                + self.config.motion_loss_weight * (d_delta + 0.5 * s_delta)
                + self.config.motion_mask_weight * (d_mask + 0.5 * s_mask)
            )
        return total

    def frame_loss(self, pair: PreparedPair, static: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        edited = replace(pair.source, static=static, dynamic=dynamic)
        predicted_gs, gs_prim_loss = self.decoder.primitive_loss(edited, pair.target)
        predicted = self.decoder.render(predicted_gs, edited)
        return self.image_loss(predicted, pair) + self.config.gs_primitive_weight * gs_prim_loss

    def image_loss(self, predicted: torch.Tensor, pair: PreparedPair) -> torch.Tensor:
        gt = pair.target.images
        l1 = F.l1_loss(predicted, gt)
        change_mask = ((pair.source.images - gt).abs().mean(dim=2, keepdim=True) > self.config.image_change_threshold).float()
        pixel_err = (predicted - gt).abs().mean(dim=2, keepdim=True)
        change_l1 = ((pixel_err * change_mask).sum(dim=(-1, -2, -3)) / change_mask.sum(dim=(-1, -2, -3)).clamp_min(1)).mean()
        lpips = self.encoder.model.lpips_loss(gt.flatten(0, 1).float(), predicted.flatten(0, 1).float()).mean()
        dssim = dssim_loss(predicted.flatten(0, 1).float(), gt.flatten(0, 1).float(), change_mask.flatten(0, 1))
        return (
            self.config.image_l1_weight * l1
            + self.config.image_change_weight * change_l1
            + self.config.image_lpips_weight * lpips
            + self.config.image_dssim_weight * dssim
        )

    @torch.inference_mode()
    def edit(self, window: PreparedWindow, steps: int | None = None) -> list[SceneTokens]:
        steps = self.config.euler_steps if steps is None else steps
        static, dynamic = window.static, window.dynamic
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for step in range(steps):
                t = static.new_full((static.shape[0],), step / steps)
                v_s, v_d, _ = self.flow(
                    static, dynamic, window.text, window.pooled_text, t, window.times, window.centers,
                    window.static, window.dynamic, window.gs_stats,
                )
                static = static + v_s.float() / steps
                dynamic = dynamic + v_d.float() / steps
        stats = window.stats
        return [
            replace(item.source, static=static[:, i] * stats.s_std + stats.s_mean,
                    dynamic=dynamic[:, i] * stats.d_std + stats.d_mean)
            for i, item in enumerate(window.pairs)
        ]

    @torch.inference_mode()
    def edit_sequence(
        self,
        pair: ScenePair,
        prompt: str | None = None,
        steps: int | None = None,
        window_size: int | None = None,
        stride: int | None = None,
    ) -> list[SceneTokens]:
        """Edit an arbitrary-length 4D sequence via overlapping sliding windows with triangular blending."""
        total = len(pair.frames)
        w_size = self.config.infer_window_size if window_size is None else window_size
        w_stride = self.config.infer_window_stride if stride is None else stride
        spans = sliding_window_spans(total, w_size, w_stride)
        if len(spans) == 1:
            return self.edit(self.prepare_window(pair, prompt, load_target=False), steps)

        acc_s: list[torch.Tensor | None] = [None] * total
        acc_d: list[torch.Tensor | None] = [None] * total
        acc_w = [0.0] * total
        base_scenes: list[SceneTokens | None] = [None] * total

        for start, end in spans:
            sub_pair = select_frames(pair, start, end - start)
            sub_edited = self.edit(self.prepare_window(sub_pair, prompt, load_target=False), steps)
            length = end - start
            for local_i, scene in enumerate(sub_edited):
                idx = start + local_i
                weight = float(min(local_i + 1, length - local_i))
                if base_scenes[idx] is None:
                    base_scenes[idx] = scene
                    acc_s[idx] = scene.static.float() * weight
                    acc_d[idx] = scene.dynamic.float() * weight
                else:
                    acc_s[idx] = acc_s[idx] + scene.static.float() * weight
                    acc_d[idx] = acc_d[idx] + scene.dynamic.float() * weight
                acc_w[idx] += weight

        return [
            replace(
                base_scenes[i],
                static=(acc_s[i] / acc_w[i]).to(base_scenes[i].static.dtype),
                dynamic=(acc_d[i] / acc_w[i]).to(base_scenes[i].dynamic.dtype),
            )
            for i in range(total)
        ]

    @torch.no_grad()
    def infer(self, pair: ScenePair, prompt: str, output_dir: str, frame_indices=None) -> None:
        edited = self.edit_sequence(pair, prompt)
        selected = range(len(pair.frames)) if frame_indices is None else frame_indices
        for idx in selected:
            frame = pair.frames[idx]
            scene = edited[idx]
            gaussians = self.decoder.decode(scene)
            frame_dir = Path(output_dir) / frame["name"]
            self.decoder.save_ply(gaussians, frame_dir / "gaussians.ply")
            images = self.decoder.render(gaussians, scene)
            for view_idx, view in enumerate(sorted(frame["views"])):
                self.decoder.save_view(images[:, view_idx:view_idx + 1], frame_dir / f"{view}.png")


def channel_stats(tokens: torch.Tensor):
    return tokens.mean(dim=(0, 1), keepdim=True), tokens.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)


def query_centers(gaussians: torch.Tensor, per_token: int) -> torch.Tensor:
    grouped = gaussians.float().reshape(gaussians.shape[0], -1, per_token, gaussians.shape[-1])
    xyz, opacity = grouped[..., :3], grouped[..., 3:4]
    return (xyz * opacity).sum(-2) / opacity.sum(-2).clamp_min(1e-8)


@torch.no_grad()
def hungarian_match(source_xyz: torch.Tensor, target_xyz: torch.Tensor) -> torch.Tensor:
    cost = torch.cdist(source_xyz.float(), target_xyz.float())
    indices = [linear_sum_assignment(m.cpu().numpy())[1] for m in cost]
    return torch.stack([torch.from_numpy(i).to(source_xyz.device) for i in indices])


@torch.no_grad()
def compute_token_change_masks(pairs: list[PreparedPair], centers: torch.Tensor, threshold: float = 0.05) -> torch.Tensor:
    """Project each frame's 3D token centers into dilated multi-view 2D change masks -> [B, T, N, 1]."""
    masks = []
    for f_idx, pair in enumerate(pairs):
        xyz = centers[:, f_idx].float()
        src_img, tgt_img = pair.source.images.float(), pair.target.images.float()
        B, V, _, H, W = src_img.shape
        change_2d = ((src_img - tgt_img).abs().mean(dim=2, keepdim=True) > threshold).float()
        change_2d = F.max_pool2d(change_2d.flatten(0, 1), kernel_size=5, stride=1, padding=2).reshape(B, V, 1, H, W)
        w2c = pair.source.camera.cam_view.transpose(-2, -1).float()
        intr = pair.source.camera.intrinsics.float()
        pts_h = torch.cat([xyz, torch.ones(B, xyz.shape[1], 1, device=xyz.device)], dim=-1)
        cam_pts = torch.einsum("bvij,bnj->bvni", w2c, pts_h)
        x, y, z = cam_pts[..., 0], cam_pts[..., 1], cam_pts[..., 2]
        z_safe = z.clamp_min(1e-3)
        u = intr[..., 0:1] * (x / z_safe) + intr[..., 2:3]
        v = intr[..., 1:2] * (y / z_safe) + intr[..., 3:4]
        in_bounds = ((z > 1e-3) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)).float()
        grid = torch.stack([(u / max(W - 1, 1)) * 2.0 - 1.0, (v / max(H - 1, 1)) * 2.0 - 1.0], dim=-1).reshape(B * V, xyz.shape[1], 1, 2)
        sampled = F.grid_sample(change_2d.reshape(B * V, 1, H, W), grid, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(B, V, xyz.shape[1])
        masks.append(((sampled * in_bounds).sum(dim=1) / in_bounds.sum(dim=1).clamp_min(1.0)).unsqueeze(-1))
    return torch.stack(masks, dim=1)


def mask_bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()
    return 0.5 * bce + 0.5 * dice


def dssim_loss(pred: torch.Tensor, gt: torch.Tensor, change_mask: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    c = pred.shape[1]
    coords = torch.arange(window_size, device=pred.device, dtype=pred.dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :])[None, None].expand(c, 1, window_size, window_size).contiguous()
    pad = window_size // 2
    mu1, mu2 = F.conv2d(pred, win, padding=pad, groups=c), F.conv2d(gt, win, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, win, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(gt * gt, win, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * gt, win, padding=pad, groups=c) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)).clamp_min(1e-8)
    dssim = (1.0 - ssim).mean(dim=1, keepdim=True)
    change_dssim = ((dssim * change_mask).sum(dim=(-1, -2, -3)) / change_mask.sum(dim=(-1, -2, -3)).clamp_min(1)).mean()
    return dssim.mean() + change_dssim


def motion_temporal_loss(
    src_tokens: torch.Tensor,
    pred_tokens: torch.Tensor,
    mask_probs: torch.Tensor,
    centers: torch.Tensor,
    sigma_pos: float = 0.35,
    max_dist: float = 0.80,
    tau_feat: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enforce motion-equivariant edit deltas and soft masks along source 3D+feature correspondences."""
    if src_tokens.shape[1] < 2:
        zero = pred_tokens.new_zeros(())
        return zero, zero

    delta = (pred_tokens - src_tokens).float()
    probs = mask_probs.float()
    delta_losses, mask_losses = [], []
    for t in range(src_tokens.shape[1] - 1):
        with torch.no_grad():
            f0 = F.normalize(src_tokens[:, t].float(), dim=-1)
            f1 = F.normalize(src_tokens[:, t + 1].float(), dim=-1)
            sim = torch.bmm(f1, f0.transpose(1, 2))
            dist_sq = torch.cdist(centers[:, t + 1].float(), centers[:, t].float(), p=2.0).pow(2)
            weights = F.softmax(sim / tau_feat - dist_sq / (2.0 * sigma_pos * sigma_pos), dim=-1)
            conf = ((sim.max(dim=-1).values > 0.5) & (dist_sq.min(dim=-1).values.sqrt() < max_dist)).float()
        warped_delta = torch.bmm(weights, delta[:, t])
        warped_prob = torch.bmm(weights, probs[:, t])
        denom = conf.sum().clamp_min(1.0)
        delta_losses.append(((delta[:, t + 1] - warped_delta).pow(2).mean(dim=-1) * conf).sum() / denom)
        mask_losses.append(((probs[:, t + 1] - warped_prob).abs().squeeze(-1) * conf).sum() / denom)
    return torch.stack(delta_losses).mean(), torch.stack(mask_losses).mean()


@torch.no_grad()
def compute_gs_spatial_stats(
    source_gs: list[torch.Tensor],
    norm_static: torch.Tensor,
    norm_dynamic: torch.Tensor,
    centers: torch.Tensor,
    per_token: int,
) -> torch.Tensor:
    """Compute per-token 22-dim 64-GS local geometry/appearance + 3D motion summary [B, T, N, 22]."""
    frame_stats = []
    for gs in source_gs:
        gs_f = gs.float()
        B = gs_f.shape[0]
        N = gs_f.shape[1] // per_token
        xyz, opacity, scale, _, rgb = gs_f.reshape(B, N, per_token, 14).split([3, 1, 3, 4, 3], dim=-1)
        log_scale = scale.clamp_min(1e-6).log().clamp(-10.0, 5.0)
        frame_stats.append(torch.cat([
            xyz.std(dim=2).clamp(0.0, 5.0),
            log_scale.mean(dim=2),
            log_scale.std(dim=2).clamp(0.0, 5.0),
            opacity.mean(dim=2),
            opacity.std(dim=2),
            rgb.mean(dim=2),
            rgb.std(dim=2),
        ], dim=-1))
    stats = torch.stack(frame_stats, dim=1)  # [B, T, N, 17]

    B, T, N, _ = stats.shape
    n_static = norm_static.shape[2]
    src_all = torch.cat([norm_static, norm_dynamic], dim=2).float()
    c_f = centers.float()
    vel = torch.zeros(B, T, N, 3, device=stats.device)
    conf_all = torch.zeros(B, T, N, 1, device=stats.device)
    if T >= 2:
        def _pair_vel(f_src, f_ref, p_src, p_ref, sigma_pos, max_dist):
            sim = torch.bmm(F.normalize(f_src, dim=-1), F.normalize(f_ref, dim=-1).transpose(1, 2))
            dist_sq = torch.cdist(p_src, p_ref, p=2.0).pow(2)
            w = F.softmax(sim / 0.1 - dist_sq / (2.0 * sigma_pos * sigma_pos), dim=-1)
            c = ((sim.max(dim=-1).values > 0.5) & (dist_sq.min(dim=-1).values.sqrt() < max_dist)).float().unsqueeze(-1)
            return (p_src - torch.bmm(w, p_ref)) * c, c

        for t in range(T):
            ref = t - 1 if t > 0 else 1
            sign = 1.0 if t > 0 else -1.0
            v_s, c_s = _pair_vel(src_all[:, t, :n_static], src_all[:, ref, :n_static],
                                 c_f[:, t, :n_static], c_f[:, ref, :n_static], 0.15, 0.35)
            v_d, c_d = _pair_vel(src_all[:, t, n_static:], src_all[:, ref, n_static:],
                                 c_f[:, t, n_static:], c_f[:, ref, n_static:], 0.35, 0.80)
            vel[:, t] = sign * torch.cat([v_s, v_d], dim=1)
            conf_all[:, t] = torch.cat([c_s, c_d], dim=1)

    vel = vel.clamp(-2.0, 2.0)
    return torch.cat([stats, vel, vel.norm(dim=-1, keepdim=True), conf_all], dim=-1)


def sliding_window_spans(total: int, window_size: int, stride: int) -> list[tuple[int, int]]:
    """Return overlapping (start, end) spans covering [0, total) for arbitrary sequence length."""
    if total <= 0:
        raise ValueError(f"total frames must be positive, got {total}")
    if total <= window_size:
        return [(0, total)]
    stride = max(1, min(stride, window_size))
    spans = []
    start = 0
    while start + window_size < total:
        spans.append((start, start + window_size))
        start += stride
    spans.append((total - window_size, total))
    return spans
