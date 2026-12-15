"""Frozen TokenGS Gaussian head and renderer."""

from pathlib import Path

import torch
from torch.nn import functional as F
from PIL import Image

from .encoder import SceneTokens


class TokenGSDecoder:
    def __init__(self, model):
        self.model = model

    def decode(self, scene: SceneTokens) -> torch.Tensor:
        tokens = torch.cat([scene.static, scene.dynamic], dim=1)
        return self.decode_tokens(tokens)

    def decode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        leading = tokens.shape[:-2]
        n_tokens, dim = tokens.shape[-2:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gaussians = self.model.activation_head(tokens.reshape(-1, n_tokens, dim)).float()
        gaussians[..., 2] = gaussians[..., 2] + self.model.opt.gaussian_z_offset
        return gaussians.reshape(*leading, -1, 14)

    def render(self, gaussians: torch.Tensor, scene: SceneTokens) -> torch.Tensor:
        return self.model.render_gaussians(gaussians, scene.camera)["images_pred"]

    def primitive_loss(self, predicted: SceneTokens, target: SceneTokens):
        """Decode Hungarian-aligned tokens; return predicted GS and combined attribute loss."""
        pred_gs = self.decode(predicted)
        with torch.no_grad():
            target_gs = self.decode(target)
        xyz, opacity, scale, quat, rgb = pred_gs.split([3, 1, 3, 4, 3], dim=-1)
        t_xyz, t_opacity, t_scale, t_quat, t_rgb = target_gs.split([3, 1, 3, 4, 3], dim=-1)
        weights = t_opacity.squeeze(-1) * (t_opacity.squeeze(-1) > 0.01)

        def wmean(err):
            return ((err * weights).sum(-1) / weights.sum(-1).clamp_min(1e-8)).mean()

        xyz_loss = wmean((xyz - t_xyz).abs().mean(-1))
        scale_loss = wmean((scale.clamp_min(1e-8).log() - t_scale.clamp_min(1e-8).log()).abs().mean(-1))
        quat_loss = wmean(1 - (F.normalize(quat, dim=-1) * F.normalize(t_quat, dim=-1)).sum(-1).abs().clamp(max=1))
        opacity_loss = (opacity - t_opacity).abs().mean()
        rgb_loss = wmean((rgb - t_rgb).abs().mean(-1))
        return pred_gs, 2 * xyz_loss + scale_loss + 0.5 * quat_loss + opacity_loss + rgb_loss

    @torch.no_grad()
    def save_ply(self, gaussians: torch.Tensor, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.gs.save_ply(gaussians, str(path))

    @staticmethod
    @torch.no_grad()
    def save_view(images: torch.Tensor, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rgb = (images[0, 0].cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype("uint8")
        Image.fromarray(rgb).save(path)
