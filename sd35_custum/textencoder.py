"""Dual CLIP-L + CLIP-G (2048-dim) frozen text encoder using SD3.5 implementations."""

import torch
from safetensors.torch import load_file
from transformers import CLIPTokenizer

from sd35_custum.other_impls import SDClipModel, SDTokenizer, SDXLClipG, SDXLClipGTokenizer


CLIP_L_CONFIG = {
    "hidden_act": "quick_gelu",
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
}

CLIP_G_CONFIG = {
    "hidden_act": "gelu",
    "hidden_size": 1280,
    "intermediate_size": 5120,
    "num_attention_heads": 20,
    "num_hidden_layers": 32,
}


class ClipLG:
    """Concatenate frozen CLIP-L (768) and OpenCLIP bigG CLIP-G (1280) -> 2048-dim."""

    output_dim = 2048

    def __init__(self, clip_l_path: str, clip_g_path: str):
        base_tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        self.l_tokenizer = SDTokenizer(tokenizer=base_tok)
        self.g_tokenizer = SDXLClipGTokenizer(tokenizer=base_tok)
        with torch.no_grad():
            self.l_model = SDClipModel(
                layer="hidden", layer_idx=-2, device="cpu", dtype=torch.float32,
                layer_norm_hidden_state=False, return_projected_pooled=False,
                textmodel_json_config=CLIP_L_CONFIG,
            )
            self.l_model.transformer.load_state_dict(load_file(clip_l_path), strict=False)
            self.g_model = SDXLClipG(CLIP_G_CONFIG, device="cpu", dtype=torch.float32)
            self.g_model.transformer.load_state_dict(load_file(clip_g_path), strict=False)
        self.l_model.requires_grad_(False).eval()
        self.g_model.requires_grad_(False).eval()

    @torch.no_grad()
    def encode(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        l_seq, l_pool = self.l_model.encode_token_weights(self.l_tokenizer.tokenize_with_weights(prompt))
        g_seq, g_pool = self.g_model.encode_token_weights(self.g_tokenizer.tokenize_with_weights(prompt))
        return torch.cat([l_seq, g_seq], dim=-1), torch.cat([l_pool, g_pool], dim=-1)
