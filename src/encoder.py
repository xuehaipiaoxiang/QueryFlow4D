"""TokenGS sequence encoder and time-conditioned static/dynamic token readout."""

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms.functional import pil_to_tensor

from datapipeline.scripts.dataset import ScenePair

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "TokenGS"))

from tokengs.models import TokenGS
from tokengs.models.input_types import EncoderLatent, ModelInputDecoder, ModelInputEncoder
from tokengs.options import config_defaults
from tokengs.utils.data import ImageTransform, ray_condition, timestep_embedding


@dataclass
class SceneTokens:
    static: torch.Tensor
    dynamic: torch.Tensor
    camera: ModelInputDecoder
    images: torch.Tensor


class TokenGSEncoder:
    def __init__(self, checkpoint: str, device: str = "cuda"):
        self.device = device
        opt = config_defaults["finetune_dl3dv_kubric_dyn_release"].evolve(evaluating=True, batch_size=1, lambda_lpips=0.05)
        self.model = TokenGS(opt).to(device).eval()
        missing, unexpected = self.model.load_state_dict(load_file(checkpoint, device="cpu"), strict=False)
        missing = [key for key in missing if "lpips_loss" not in key]
        if missing or unexpected:
            raise RuntimeError(f"TokenGS checkpoint mismatch: {missing[:3]}, {unexpected[:3]}")
        self.model.requires_grad_(False)
        self.image_transform = ImageTransform(crop_size=opt.img_size, sample_size=opt.img_size, max_crop=True)

    def read_view(self, pair: ScenePair, side: str, frame: dict, view_id: str):
        with Image.open(pair.image(side, frame, view_id)) as image:
            rgb = pil_to_tensor(image.convert("RGB")).float() / 255
        rgb, shift, scale, _ = self.image_transform.preprocess_images(rgb[None])
        camera = frame["views"][view_id]
        fx, fy, cx, cy = camera["intrinsics"]
        intrinsics = torch.tensor([fx * scale[0], fy * scale[1], (cx + shift[0]) * scale[0], (cy + shift[1]) * scale[1]])
        return rgb[0], torch.tensor(camera["c2w"], dtype=torch.float32), intrinsics

    @staticmethod
    def normalized_time(pair: ScenePair, frame: dict) -> float:
        start, end = pair.time_bounds or (pair.frames[0]["time"], pair.frames[-1]["time"])
        return (frame["time"] - start) / max(end - start, 1e-8)

    @torch.no_grad()
    def encode(self, pair: ScenePair, side: str = "source") -> list[SceneTokens]:
        scenes = []
        for index, frame in enumerate(pair.frames):
            latent = self.encode_frame(pair, side, frame)
            scenes.append(self.tokens_from_latent(pair, side, index, latent))
        return scenes

    @torch.no_grad()
    def encode_frame(self, pair: ScenePair, side: str, frame: dict) -> EncoderLatent:
        opt = self.model.opt
        loaded = [self.read_view(pair, side, frame, view) for view in sorted(frame["views"])]
        images = torch.stack([item[0] for item in loaded])
        c2w = torch.stack([item[1] for item in loaded])
        intrinsics = torch.stack([item[2] for item in loaded])
        height, width = opt.img_size
        plucker, rays_o, rays_d = ray_condition(intrinsics[None], c2w[None], height, width, device="cpu")
        times = torch.full((len(loaded),), self.normalized_time(pair, frame))
        time_embedding = timestep_embedding(times, opt.time_embedding_dim)[:, :, None, None].expand(-1, -1, height, width)
        mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        model_input = ModelInputEncoder(
            images_rgb=((images - mean) / std)[None].to(self.device),
            plucker=plucker[None].to(self.device),
            rays_os=rays_o[None].to(self.device),
            rays_ds=rays_d[None].to(self.device),
            intrinsics_input=intrinsics[None].to(self.device),
            cam_to_world_input=c2w[None].to(self.device),
            time_embedding_input=time_embedding[None].to(self.device),
            images_rgb_unnormalized=images[None].to(self.device),
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.forward_encoder(model_input)

    def camera_at(self, pair: ScenePair, side: str, frame_index: int, view_id: str) -> tuple[ModelInputDecoder, torch.Tensor]:
        frame = pair.frames[frame_index]
        image, c2w, intrinsics = self.read_view(pair, side, frame, view_id)
        height, width = self.model.opt.img_size
        time = self.normalized_time(pair, frame)
        time_embedding = timestep_embedding(torch.tensor([time]), self.model.opt.time_embedding_dim)
        time_embedding = time_embedding[None, :, :, None, None].expand(1, 1, -1, height, width)
        camera = ModelInputDecoder(
            time_embedding_target=time_embedding.to(self.device),
            cam_view=torch.inverse(c2w)[None, None].transpose(-2, -1).to(self.device),
            intrinsics=intrinsics[None, None].to(self.device),
        )
        return camera, image[None, None].to(self.device)

    def frame_at(self, pair: ScenePair, side: str, frame_index: int) -> tuple[ModelInputDecoder, torch.Tensor]:
        views = sorted(pair.frames[frame_index]["views"])
        loaded = [self.camera_at(pair, side, frame_index, view_id) for view_id in views]
        cameras, images = zip(*loaded)
        camera = ModelInputDecoder(
            time_embedding_target=cameras[0].time_embedding_target,
            cam_view=torch.cat([item.cam_view for item in cameras], dim=1),
            intrinsics=torch.cat([item.intrinsics for item in cameras], dim=1),
        )
        return camera, torch.cat(images, dim=1)

    @torch.no_grad()
    def tokens_from_latent(
        self, pair: ScenePair, side: str, frame_index: int,
        latent: EncoderLatent, view_id: str | None = None,
    ) -> SceneTokens:
        camera, image = (
            self.camera_at(pair, side, frame_index, view_id)
            if view_id is not None else self.frame_at(pair, side, frame_index)
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = self.model._apply_time_embedding_to_gs_tokens(self.model.get_gs_tokens(1), camera)
            for block in self.model.enc_dec_backbone.decoder_blocks:
                tokens = block(tokens, latent.keys, latent.values)
        split = self.model.opt.num_gs_tokens
        return SceneTokens(tokens[:, :split].float(), tokens[:, split:].float(), camera, image)
