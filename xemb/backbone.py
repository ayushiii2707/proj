"""Frozen pretrained vision-language backbone from the SmolVLA stack.

SmolVLA (lerobot/smolvla_base) uses HuggingFaceTB/SmolVLM2-500M-Video-Instruct with the
language model truncated to its first 16 layers (config `num_vlm_layers=16`) and the VLM frozen
(`train_expert_only=True`). We load the same weights and the same truncation depth.

Fusion design (documented limitation): images and text are encoded SEPARATELY by the frozen
backbone (vision encoder + connector for images; 16-layer LM for instruction text) and fused
by the trainable head. This lets image features be cached once and reused across all
conditions, which differ only in the text label. It is late fusion, unlike SmolVLA's
joint prefix.
"""
import numpy as np
import torch

VLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REVISION = None  # filled from local snapshot hash in manifests (see scripts/cache_features.py)
N_VLM_LAYERS = 16
import os
IMG_RES = int(os.environ.get("XEMB_RES", "256"))
FEAT_DIR = "data/features" if IMG_RES == 256 else f"data/features_r{IMG_RES}"
BLANK_INSTRUCTION = "<blank>"


class FrozenBackbone:
    def __init__(self, device="mps", dtype=torch.float16):
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        m = AutoModelForImageTextToText.from_pretrained(VLM_ID, dtype=dtype).eval()
        self.vlm = m.model.to(device)
        for p in self.vlm.parameters():
            p.requires_grad_(False)
        self.tok = AutoTokenizer.from_pretrained(VLM_ID)
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def encode_images(self, imgs_uint8: np.ndarray) -> torch.Tensor:
        """(B,H,W,3) uint8 at IMG_RES -> (B, 16, 960) visual tokens."""
        x = torch.from_numpy(np.ascontiguousarray(imgs_uint8)).to(self.device).permute(0, 3, 1, 2).to(self.dtype)
        if x.shape[-1] != IMG_RES:
            x = torch.nn.functional.interpolate(x, size=(IMG_RES, IMG_RES), mode="bilinear", align_corners=False)
        x = x / 255.0 * 2 - 1  # SmolVLM image normalisation (mean 0.5, std 0.5)
        v = self.vlm.vision_model(pixel_values=x).last_hidden_state
        return self.vlm.connector(v)

    @torch.no_grad()
    def encode_text(self, texts):
        """list[str] -> (tokens (N,L,960) float16 cpu, mask (N,L) bool)."""
        enc = self.tok(texts, return_tensors="pt", padding=True)
        ids, mask = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        out = self.vlm.text_model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        h = out.hidden_states[N_VLM_LAYERS]
        return h.float().cpu(), mask.bool().cpu()
