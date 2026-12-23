#!/usr/bin/env python
# coding=utf-8
"""
HiDream-O1-Image Super-Resolution Inference Script.

Architecture: Qwen3VL-based pixel-space flow matching (NO VAE).
  - PATCH_SIZE = 32; input/output are patchified pixels in [-1, 1]
  - One-step SR: feed patchified LQ image as vinputs at fixed t_pixeldit,
                 get x0 prediction directly (no decoder needed)
  - Optional Path A: LQ fed through Vision Encoder (use_vlm_ref)
  - Optional Path B: pixel-shifted LQ as extra ref branch (use_lq_ref)
"""

import sys
import os
import argparse
import time
from PIL import Image
import torch
import torch.nn.functional as F
import einops
from torchvision import transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

from infer.wavelet_color_fix import adain_color_fix, wavelet_color_fix
import glob

PATCH_SIZE = 32  # HiDream-O1-Image native patch size


# ---------------------------------------------------------------------------
# Pixel patchify / unpatchify helpers
# ---------------------------------------------------------------------------

def patchify(img: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] -> [B, H/P*W/P, 3*P*P]"""
    return einops.rearrange(
        img, "B C (H p1) (W p2) -> B (H W) (C p1 p2)",
        p1=PATCH_SIZE, p2=PATCH_SIZE,
    )


def unpatchify(x: torch.Tensor, h_patches: int, w_patches: int) -> torch.Tensor:
    """[B, H/P*W/P, 3*P*P] -> [B, 3, H, W]"""
    return einops.rearrange(
        x, "B (H W) (C p1 p2) -> B C (H p1) (W p2)",
        H=h_patches, W=w_patches, p1=PATCH_SIZE, p2=PATCH_SIZE,
    )


def find_layer_lora_modules(model, layer_idx: int, adapter_name: str):
    """
    Return list of (module_name, module) for all LoRA-wrapped submodules
    belonging to decoder `layer_idx` (matched via '.layers.<idx>.' in the
    full module path) that have the given adapter registered.
    """
    hits = []
    needle = f".layers.{layer_idx}."
    for name, module in model.named_modules():
        if needle not in name:
            continue
        if hasattr(module, "lora_B") and adapter_name in module.lora_B:
            hits.append((name, module))
    return hits


def zero_out_layers(model, layer_ids, adapter_name: str):
    """
    Permanently zero `lora_B` weights for the given decoder layers, so that
    ΔW = lora_B @ lora_A = 0 for those layers (equivalent to skipping LoRA
    on them). Intended for one-shot ablation inference (no restore needed).
    """
    if not layer_ids:
        return
    for layer_idx in layer_ids:
        hits = find_layer_lora_modules(model, layer_idx, adapter_name)
        if not hits:
            print(f"[ablate] layer {layer_idx}: no LoRA modules found, skipping")
            continue
        for name, module in hits:
            module.lora_B[adapter_name].weight.data.zero_()
        print(f"[ablate] zeroed LoRA lora_B for layer {layer_idx} "
              f"({len(hits)} modules)")


def spatial_shift(img: torch.Tensor, shift: int) -> torch.Tensor:
    """
    Reflect-pad then crop to shift `img` by `shift` pixels in both H and W
    without introducing wrap-around artifacts (unlike torch.roll).

    img : [B, 3, H, W]  ->  returns [B, 3, H, W]
    """
    if shift == 0:
        return img
    s = abs(shift)
    padded = F.pad(img, (s, s, s, s), mode="reflect")
    off = s + shift
    H, W = img.shape[-2:]
    return padded[..., off:off + H, off:off + W]



# ---------------------------------------------------------------------------
# Text-sample builders (mirrors train_hidream_patch2.py)
# ---------------------------------------------------------------------------

def build_t2i_text_sample_with_ref(
    prompt, height, width, tokenizer, processor, model_config,
):
    """
    Build a HiDream-O1-Image text sample with two image branches:
      tgt (type=1) + ref (type=2), both at the same resolution.
    Ref branch carries patchified LQ (optionally shifted) as vinputs.
    """
    from hidream_models.utils import get_rope_index_fix_point
    from hidream_models.pipeline import TIMESTEP_TOKEN_NUM as _TTN

    image_token_id        = model_config.image_token_id
    video_token_id        = model_config.video_token_id
    vision_start_token_id = model_config.vision_start_token_id

    h_patches = height // PATCH_SIZE
    w_patches = width  // PATCH_SIZE
    image_len = h_patches * w_patches

    boi_token = getattr(tokenizer, "boi_token", "<|boi_token|>")
    tms_token = getattr(tokenizer, "tms_token", "<|tms_token|>")

    messages = [{"role": "user", "content": prompt}]
    template_caption = (
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        + boi_token
        + tms_token * _TTN
    )
    input_ids = tokenizer.encode(template_caption, return_tensors="pt", add_special_tokens=False)

    image_grid_thw_tgt = torch.tensor([[1, h_patches, w_patches]], dtype=torch.int64)
    image_grid_thw_ref = torch.tensor([[1, h_patches, w_patches]], dtype=torch.int64)
    image_grid_thw_all = torch.cat([image_grid_thw_tgt, image_grid_thw_ref], dim=0)

    vt_tgt = torch.full((1, image_len), image_token_id, dtype=input_ids.dtype)
    vt_tgt[0, 0] = vision_start_token_id
    vt_ref = torch.full((1, image_len), image_token_id, dtype=input_ids.dtype)
    vt_ref[0, 0] = vision_start_token_id
    vision_tokens = torch.cat([vt_tgt, vt_ref], dim=1)
    input_ids_pad = torch.cat([input_ids, vision_tokens], dim=-1)

    position_ids, _ = get_rope_index_fix_point(
        1, image_token_id, video_token_id, vision_start_token_id,
        input_ids=input_ids_pad, image_grid_thw=image_grid_thw_all,
        video_grid_thw=None, attention_mask=None,
        skip_vision_start_token=[1, 1],
    )

    txt_seq_len = input_ids.shape[-1]
    all_seq_len = position_ids.shape[-1]

    token_types = torch.zeros((1, all_seq_len), dtype=input_ids.dtype)
    bgn = txt_seq_len - _TTN
    token_types[0, bgn: bgn + image_len + _TTN] = 1
    end_tgt = bgn + image_len + _TTN
    token_types[0, end_tgt: end_tgt + image_len] = 2
    token_types[0, txt_seq_len - _TTN: txt_seq_len] = 3

    vinput_mask = torch.logical_or(token_types == 1, token_types == 2)
    token_types_bin = (token_types > 0).to(token_types.dtype)

    return {
        "input_ids":    input_ids,
        "position_ids": position_ids,
        "token_types":  token_types_bin,
        "vinput_mask":  vinput_mask,
    }


def build_text_sample_with_vlm(
    prompt, height, width, tokenizer, processor, model_config,
    vlm_cond_size: int = 384,
    include_path_b_ref: bool = False,
):
    """
    Build a HiDream-O1 text sample with a Vision-Encoder reference branch (path A).
    """
    from hidream_models.utils import get_rope_index_fix_point
    from hidream_models.pipeline import TIMESTEP_TOKEN_NUM as _TTN
    from PIL import Image as PILImage
    import numpy as np

    image_token_id        = model_config.image_token_id
    video_token_id        = model_config.video_token_id
    vision_start_token_id = model_config.vision_start_token_id
    spatial_merge_size    = model_config.vision_config.spatial_merge_size

    h_patches = height // PATCH_SIZE
    w_patches = width  // PATCH_SIZE
    image_len = h_patches * w_patches

    boi_token = getattr(tokenizer, "boi_token", "<|boi_token|>")
    tms_token = getattr(tokenizer, "tms_token", "<|tms_token|>")

    dummy_pil = PILImage.fromarray(
        __import__("numpy").zeros((vlm_cond_size, vlm_cond_size, 3), dtype=__import__("numpy").uint8)
    )

    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    template_caption = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    proc = processor(
        text=[template_caption], images=[dummy_pil],
        padding="longest", return_tensors="pt",
    )
    input_ids_tail = tokenizer.encode(
        boi_token + tms_token * _TTN,
        return_tensors="pt", add_special_tokens=False,
    )
    input_ids = torch.cat([proc.input_ids, input_ids_tail], dim=-1)

    igthw_cond = proc.image_grid_thw.clone()
    igthw_cond[0, 1] //= spatial_merge_size
    igthw_cond[0, 2] //= spatial_merge_size
    igthw_tgt = torch.tensor([[1, h_patches, w_patches]], dtype=torch.int64)

    grids = [igthw_cond, igthw_tgt]
    skip_list = [0, 1]
    if include_path_b_ref:
        igthw_ref_b = torch.tensor([[1, h_patches, w_patches]], dtype=torch.int64)
        grids.append(igthw_ref_b)
        skip_list.append(1)
    igthw_all = torch.cat(grids, dim=0)

    vt_tgt = torch.full((1, image_len), image_token_id, dtype=input_ids.dtype)
    vt_tgt[0, 0] = vision_start_token_id
    vision_tokens_list = [vt_tgt]
    if include_path_b_ref:
        vt_ref_b = torch.full((1, image_len), image_token_id, dtype=input_ids.dtype)
        vt_ref_b[0, 0] = vision_start_token_id
        vision_tokens_list.append(vt_ref_b)
    vision_tokens = torch.cat(vision_tokens_list, dim=1)
    input_ids_pad = torch.cat([input_ids, vision_tokens], dim=-1)

    position_ids, _ = get_rope_index_fix_point(
        1, image_token_id, video_token_id, vision_start_token_id,
        input_ids=input_ids_pad, image_grid_thw=igthw_all,
        video_grid_thw=None, attention_mask=None,
        skip_vision_start_token=skip_list,
    )

    txt_seq_len = input_ids.shape[-1]
    all_seq_len = position_ids.shape[-1]

    token_types = torch.zeros((1, all_seq_len), dtype=input_ids.dtype)
    bgn = txt_seq_len - _TTN
    token_types[0, bgn: bgn + image_len + _TTN] = 1
    end_tgt = bgn + image_len + _TTN
    if include_path_b_ref:
        token_types[0, end_tgt: end_tgt + image_len] = 2
    token_types[0, txt_seq_len - _TTN: txt_seq_len] = 3

    vinput_mask = torch.logical_or(token_types == 1, token_types == 2)
    token_types_bin = (token_types > 0).to(token_types.dtype)

    return {
        "input_ids":    input_ids,
        "position_ids": position_ids,
        "token_types":  token_types_bin,
        "vinput_mask":  vinput_mask,
        "vlm_image_grid_thw": proc.image_grid_thw,
    }


def lq_to_vlm_pixel_values(lq_imgs, processor, cond_size):
    """
    Convert a batch of LQ tensors in [-1, 1] to Qwen3VL image_processor's
    pixel_values + image_grid_thw, by routing through PIL.

    lq_imgs : [B, 3, H, W] in [-1, 1]
    Returns : pixel_values [Sum_N_patches, patch_dim], image_grid_thw [B, 3]
    """
    from PIL import Image as PILImage
    import numpy as np

    with torch.no_grad():
        imgs = ((lq_imgs.detach().float() + 1.0) / 2.0).clamp(0, 1)
        imgs = F.interpolate(imgs, size=(cond_size, cond_size),
                             mode="bilinear", align_corners=False)
        imgs = imgs.cpu()

    pils = []
    for i in range(imgs.shape[0]):
        arr = (imgs[i].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        pils.append(PILImage.fromarray(arr))

    # Use the underlying image_processor directly to avoid the text-required
    # check in Qwen3VLProcessor.__call__ (it iterates `text[i]` even when only
    # images are needed).
    image_proc = getattr(processor, "image_processor", processor)
    proc = image_proc(images=pils, return_tensors="pt")
    return proc.pixel_values, proc.image_grid_thw


# ---------------------------------------------------------------------------
# Inference class
# ---------------------------------------------------------------------------

class HiDream_O1_Infer:
    def __init__(
        self,
        hidream_o1_src: str,
        hidream_o1_model_path: str,
        lora_path: str,
        device: str = "cuda:0",
        weight_dtype: torch.dtype = torch.bfloat16,
        t_pixeldit: float = 0.5,
        resolution: int = 1024,
        sr_prompt: str = "",
        use_flash_attn: bool = False,
        use_lq_ref: bool = False,
        lq_ref_shift: int = 16,
        use_vlm_ref: bool = False,
        vlm_cond_size: int = 384,
        shift_blend: bool = False,
        shift_blend_offset: int = 16,
        ablate_layers: list = None,
        adapter_name: str = "hidream_sr_adapter",
    ):

        self.device = device
        self.weight_dtype = weight_dtype
        self.t_pixeldit = t_pixeldit
        self.resolution = resolution
        self.use_flash_attn = use_flash_attn
        self.use_lq_ref = use_lq_ref
        self.lq_ref_shift = lq_ref_shift
        self.use_vlm_ref = use_vlm_ref
        self.vlm_cond_size = vlm_cond_size
        # Shift-blend dual-pass to eliminate patch-grid artifacts at inference.
        # Run the model on (1) original LQ and (2) LQ shifted by P/2 pixels;
        # un-shift output of pass 2 and average with pass 1. The patch grid
        # boundaries fall on different pixel positions in the two passes, so
        # the grid artifacts mutually cancel in the average.
        self.shift_blend = shift_blend
        self.shift_blend_offset = shift_blend_offset

        # Add HiDream-O1-Image source to path
        if hidream_o1_src not in sys.path:
            sys.path.insert(0, hidream_o1_src)

        # ── Import HiDream-O1-Image local source ──────────────────────────────
        # hidream_src = hidream_o1_src  # e.g. /path/to/HiDream-O1-Image-main
        # if hidream_src not in sys.path:
        #     sys.path.insert(0, hidream_src)
        # from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration
        # from models.pipeline import build_t2i_text_sample, TIMESTEP_TOKEN_NUM

        from hidream_models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration
        from hidream_models.pipeline import build_t2i_text_sample

        from transformers import AutoProcessor
        from peft import PeftModel

        # Load processor and model
        print(f"Loading processor from {hidream_o1_model_path}")
        self.processor = AutoProcessor.from_pretrained(hidream_o1_model_path)

        # Attach special tokens
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        tokenizer.boi_token = "<|boi_token|>"
        tokenizer.bor_token = "<|bor_token|>"
        tokenizer.eor_token = "<|eor_token|>"
        tokenizer.bot_token = "<|bot_token|>"
        tokenizer.tms_token = "<|tms_token|>"
        print(f"Loading model from {hidream_o1_model_path}")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            hidream_o1_model_path,
            torch_dtype=weight_dtype,
            device_map=None,
        )
        self.model.requires_grad_(False)
        self.model.eval()

        # Load LoRA
        adapter_path = lora_path
        if not os.path.exists(os.path.join(lora_path, "adapter_config.json")):
            sub_adapter = os.path.join(lora_path, "hidream_sr_adapter")
            if os.path.exists(os.path.join(sub_adapter, "adapter_config.json")):
                adapter_path = sub_adapter
        print(f"Loading LoRA from {adapter_path}")
        self.model = PeftModel.from_pretrained(
            self.model,
            adapter_path,
            adapter_name="hidream_sr_adapter",
        )
        self.model.to(device)
        self.model.eval()

        # ── Optional layer-wise LoRA ablation ──────────────────────────────
        # Permanently zero out lora_B for the given decoder layers, so their
        # LoRA contribution (delta_W = lora_B @ lora_A) becomes 0, equivalent
        # to running those layers with base (non-finetuned) weights only.
        # Useful for causal-importance probing: does removing a layer's
        # LoRA help or hurt the SR output?
        self.ablate_layers = list(ablate_layers) if ablate_layers else []
        if self.ablate_layers:
            zero_out_layers(self.model, self.ablate_layers, adapter_name)
            print(f"[ablate] active ablated layers: {self.ablate_layers}")

        # Pre-compute text tokens (same resolution & prompt → cached once)
        h_patches = resolution // PATCH_SIZE
        w_patches = resolution // PATCH_SIZE
        self.h_patches = h_patches
        self.w_patches = w_patches
        self.n_tgt_tokens = h_patches * w_patches

        print(
            f"[ref-branch] use_lq_ref={use_lq_ref}  lq_ref_shift={lq_ref_shift}  "
            f"use_vlm_ref={use_vlm_ref}  vlm_cond_size={vlm_cond_size}"
        )

        if use_vlm_ref:
            text_sample = build_text_sample_with_vlm(
                prompt=sr_prompt,
                height=resolution,
                width=resolution,
                tokenizer=tokenizer,
                processor=self.processor,
                model_config=self.model.config,
                vlm_cond_size=vlm_cond_size,
                include_path_b_ref=use_lq_ref,
            )
        elif use_lq_ref:
            text_sample = build_t2i_text_sample_with_ref(
                prompt=sr_prompt,
                height=resolution,
                width=resolution,
                tokenizer=tokenizer,
                processor=self.processor,
                model_config=self.model.config,
            )
        else:
            text_sample = build_t2i_text_sample(
                prompt=sr_prompt,
                height=resolution,
                width=resolution,
                tokenizer=tokenizer,
                processor=self.processor,
                model_config=self.model.config,
            )

        # Cache on device
        self._cached_input_ids    = text_sample["input_ids"].to(device)
        self._cached_position_ids = text_sample["position_ids"].to(device)
        self._cached_token_types  = text_sample["token_types"].to(device)
        self._cached_vinput_mask  = text_sample["vinput_mask"][0].to(device)  # [total_seq] bool
        self._cached_vlm_grid_thw = text_sample.get("vlm_image_grid_thw", None)

        print(
            f"Model loaded. t_pixeldit={t_pixeldit}, resolution={resolution}, "
            f"n_vinput_tokens={self._cached_vinput_mask.sum().item()} "
            f"(tgt={self.n_tgt_tokens}"
            f"{', path-B ref=' + str(self.n_tgt_tokens) if use_lq_ref else ''}"
            f"{', path-A VLM' if use_vlm_ref else ''})"
        )

    @torch.no_grad()
    def __call__(self, lq_img: torch.Tensor, tile_size: int = 128, tile_overlap: int = 64):
        """
        lq_img : [1, 3, H, W] in [-1, 1]
        returns: [1, 3, H, W] in [-1, 1], inference_time
        """
        start_time = time.time()

        _, _, H, W = lq_img.shape

        if H == self.resolution and W == self.resolution:
            if self.shift_blend:
                output = self._inference_shift_blend(lq_img)
            else:
                output = self._inference_single(lq_img)
        else:
            output = self._inference_tiled(lq_img, tile_size, tile_overlap)

        inference_time = time.time() - start_time
        return output, inference_time

    def _inference_single(self, lq_img: torch.Tensor) -> torch.Tensor:
        """Single tile inference for exact resolution match."""
        bsz = lq_img.shape[0]

        # Patchify main branch: [B, 3, H, W] -> [B, N, 3*P*P]
        z_lq = patchify(lq_img.float()).to(self.weight_dtype)

        # Path B: LQ+noise ref branch — matches train_hidream_patch_ref.py
        # Training uses HQ+noise; inference uses LQ+noise (no HQ available).
        if self.use_lq_ref:
            lq_ref = lq_img.float()
            noise = torch.randn_like(lq_img)
            # Fixed t_ref for deterministic inference; 0.2 keeps 80% LQ signal
            t_ref = 0.8
            lq_ref = (1 - t_ref) * lq_ref + t_ref * noise
            lq_ref = spatial_shift(lq_ref, self.lq_ref_shift)
            z_ref = patchify(lq_ref).to(self.weight_dtype)
            vinputs = torch.cat([z_lq, z_ref], dim=1)   # [B, 2N, 3*P*P]
        else:
            vinputs = z_lq                               # [B, N, 3*P*P]

        # Expand pre-computed text tokens to batch size
        input_ids    = self._cached_input_ids.expand(bsz, -1)
        position_ids = self._cached_position_ids.expand(-1, bsz, -1)
        token_types  = self._cached_token_types.expand(bsz, -1)

        t = torch.full((bsz,), self.t_pixeldit, device=self.device, dtype=self.weight_dtype)

        # Path A: feed LQ through Vision Encoder
        extra_kwargs = {}
        if self.use_vlm_ref:
            pixel_values, vlm_grid = lq_to_vlm_pixel_values(
                lq_img, self.processor, self.vlm_cond_size,
            )
            extra_kwargs["pixel_values"]   = pixel_values.to(self.device, self.weight_dtype)
            extra_kwargs["image_grid_thw"] = vlm_grid.to(self.device)

        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            vinputs=vinputs,
            timestep=t,
            token_types=token_types,
            use_flash_attn=self.use_flash_attn,
            **extra_kwargs,
        )

        # x_pred: [B, total_seq, C*P*P]
        # vinput_mask covers tgt (+ref if use_lq_ref). Only first N are the prediction.
        mask = self._cached_vinput_mask                                           # [total_seq] bool
        x_pred_vis = outputs.x_pred[:, mask, :][:, :self.n_tgt_tokens, :]       # [B, N, C*P*P]

        # Unpatchify: [B, N, C*P*P] -> [B, 3, H, W]
        pred_img = unpatchify(x_pred_vis.float(), self.h_patches, self.w_patches)
        return pred_img

    def _inference_shift_blend(self, lq_img: torch.Tensor) -> torch.Tensor:
        """
        Dual-pass shift-blend to suppress patch-grid artifacts.

        Pass 1: run model on original LQ → pred1
        Pass 2: shift LQ by +offset px (reflect-pad+crop) → run model → pred2
                un-shift pred2 by -offset → pred2_aligned

        Because the model's patch grid (every PATCH_SIZE pixels) is fixed in
        input coordinates, the seams in pred1 and pred2_aligned fall at
        different pixel positions. Averaging cancels most of the grid.

        Crop a border = offset to avoid reflect-pad artifacts near edges,
        then pad back via reflect to keep output shape unchanged.
        """
        off = self.shift_blend_offset
        pred1 = self._inference_single(lq_img)

        lq_shifted = spatial_shift(lq_img, off)
        pred2_shifted = self._inference_single(lq_shifted)
        pred2 = spatial_shift(pred2_shifted, -off)

        # Border region of pred2 is contaminated by reflect padding; weight it
        # down (mask=0 in border, mask=1 elsewhere), so pred1 dominates there.
        B, C, H, W = lq_img.shape
        mask = torch.ones((1, 1, H, W), device=lq_img.device, dtype=pred1.dtype)
        if off > 0:
            mask[:, :, :off, :]  = 0.0
            mask[:, :, -off:, :] = 0.0
            mask[:, :, :, :off]  = 0.0
            mask[:, :, :, -off:] = 0.0

        # Weighted average: where mask=1 → 0.5/0.5 blend; where mask=0 → pred1 only
        blended = pred1 * (1.0 - 0.5 * mask) + pred2 * (0.5 * mask)
        return blended

    def _inference_tiled(self, lq_img: torch.Tensor, tile_size: int, tile_overlap: int) -> torch.Tensor:
        """Tile-based inference for arbitrary image sizes."""
        _, _, H, W = lq_img.shape

        stride = tile_size - tile_overlap
        h_positions = list(range(0, H - tile_size + 1, stride))
        w_positions = list(range(0, W - tile_size + 1, stride))

        if not h_positions or h_positions[-1] + tile_size < H:
            h_positions.append(max(0, H - tile_size))
        if not w_positions or w_positions[-1] + tile_size < W:
            w_positions.append(max(0, W - tile_size))

        output    = torch.zeros_like(lq_img)
        weight_map = torch.zeros_like(lq_img[:, :1, :, :])

        for h_pos in h_positions:
            for w_pos in w_positions:
                tile = lq_img[:, :, h_pos:h_pos + tile_size, w_pos:w_pos + tile_size]

                # Resize to model resolution
                tile_resized = TF.resize(tile, (self.resolution, self.resolution), antialias=True)

                # Use shift-blend for each tile if enabled
                if self.shift_blend:
                    tile_pred = self._inference_shift_blend(tile_resized)
                else:
                    tile_pred = self._inference_single(tile_resized)

                # Resize back
                tile_pred = TF.resize(tile_pred, (tile_size, tile_size), antialias=True)

                # Gaussian-like weight mask (higher weight in center)
                weight = torch.ones((1, 1, tile_size, tile_size), device=lq_img.device)
                weight[:, :, :tile_overlap // 2, :]  *= 0.5
                weight[:, :, -tile_overlap // 2:, :] *= 0.5
                weight[:, :, :, :tile_overlap // 2]  *= 0.5
                weight[:, :, :, -tile_overlap // 2:] *= 0.5

                output[:, :, h_pos:h_pos + tile_size, w_pos:w_pos + tile_size]    += tile_pred * weight
                weight_map[:, :, h_pos:h_pos + tile_size, w_pos:w_pos + tile_size] += weight

        output = output / (weight_map + 1e-8)
        return output


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    hidream = HiDream_O1_Infer(
        hidream_o1_src=args.hidream_o1_src,
        hidream_o1_model_path=args.hidream_o1_model_path,
        lora_path=args.lora_path,
        device=args.device,
        weight_dtype=args.weight_dtype,
        t_pixeldit=args.t_pixeldit,
        resolution=args.process_size,
        sr_prompt=args.sr_prompt,
        use_flash_attn=args.use_flash_attn,
        use_lq_ref=args.use_lq_ref,
        lq_ref_shift=args.lq_ref_shift,
        use_vlm_ref=args.use_vlm_ref,
        vlm_cond_size=args.vlm_cond_size,
        shift_blend=args.shift_blend,
        shift_blend_offset=args.shift_blend_offset,
        ablate_layers=args.ablate_layers,
    )

    if ".txt" in args.input_image:
        with open(args.input_image, 'r') as f:
            image_names = [l.strip() for l in f.readlines()]
    else:
        if os.path.isdir(args.input_image):
            image_names = sorted(
                glob.glob(f"{args.input_image}/*.png") +
                glob.glob(f"{args.input_image}/*.jpg") +
                glob.glob(f"{args.input_image}/*.jpeg")
            )
        else:
            image_names = [args.input_image]

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"There are {len(image_names)} images.")

    total_time = 0
    for image_name in tqdm(image_names):
        input_image = Image.open(image_name).convert('RGB')
        ori_width, ori_height = input_image.size
        rscale = args.upscale
        resize_flag = False

        if ori_width < args.process_size // rscale or ori_height < args.process_size // rscale:
            scale = (args.process_size // rscale) / min(ori_width, ori_height)
            input_image = input_image.resize((int(scale * ori_width), int(scale * ori_height)))
            resize_flag = True

        input_image = input_image.resize((input_image.size[0] * rscale, input_image.size[1] * rscale))

        # Align to PATCH_SIZE (32)
        new_width  = input_image.width  - input_image.width  % PATCH_SIZE
        new_height = input_image.height - input_image.height % PATCH_SIZE
        input_image = input_image.resize((new_width, new_height), Image.LANCZOS)
        bname = os.path.basename(image_name).split('.')[0] + ".png"

        tile_size    = args.process_size
        tile_overlap = tile_size // 2

        with torch.no_grad():
            lq_img = TF.to_tensor(input_image).unsqueeze(0).to(
                device=args.device, dtype=args.weight_dtype
            ) * 2 - 1
            output_image, inference_time = hidream(lq_img, tile_size, tile_overlap)
            total_time += inference_time

        output_image = output_image * 0.5 + 0.5
        output_image = torch.clip(output_image, 0, 1).float()
        output_pil = transforms.ToPILImage()(output_image[0].cpu())

        if args.align_method == 'adain':
            output_pil = adain_color_fix(target=output_pil, source=input_image)
        elif args.align_method == 'wavelet':
            output_pil = wavelet_color_fix(target=output_pil, source=input_image)

        if resize_flag:
            output_pil = output_pil.resize((int(args.upscale * ori_width), int(args.upscale * ori_height)))
        output_pil.save(os.path.join(args.output_dir, bname))

    print(f"Average inference time: {total_time / len(image_names):.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HiDream-O1 Inference Script")

    parser.add_argument("--input_image", type=str, required=True,
                        help="Path to input image, directory, or .txt file with image paths")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory for output results")
    parser.add_argument("--hidream_o1_src", type=str, required=True,
                        help="Path to HiDream-O1-Image source tree")
    parser.add_argument("--hidream_o1_model_path", type=str, required=True,
                        help="Path to HiDream-O1-Image model (HuggingFace repo or local)")
    parser.add_argument("--lora_path", type=str, required=True,
                        help="Path to LoRA model weights")

    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--process_size", type=int, default=1024,
                        help="Processing tile size (must be multiple of 32)")
    parser.add_argument("--upscale", type=int, default=1,
                        help="Upscaling factor")
    parser.add_argument("--align_method", type=str, default="adain",
                        choices=["wavelet", "adain", "nofix"])
    parser.add_argument("--weight_dtype", type=str, default="bf16",
                        choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--t_pixeldit", type=float, default=0.5,
                        help="Timestep for pixel-space prediction (0=clean, 1=noise)")
    parser.add_argument("--sr_prompt", type=str,
                        default="Enhance this image to high quality with sharp details and natural textures")
    parser.add_argument("--use_flash_attn", action="store_true")

    # ── Reference branch (Path B: pixel-shifted LQ) ──────────────────────
    parser.add_argument("--use_lq_ref", action="store_true",
                        help="Enable pixel-shifted LQ as extra ref branch (path B)")
    parser.add_argument("--lq_ref_shift", type=int, default=0,
                        help="Pixel shift for LQ ref branch (0=none, 16=P/2, 8=P/4)")

    # ── Reference branch (Path A: Vision Encoder) ────────────────────────
    parser.add_argument("--use_vlm_ref", action="store_true",
                        help="Enable LQ through Vision Encoder as ref (path A)")
    parser.add_argument("--vlm_cond_size", type=int, default=384,
                        help="Resize size for LQ fed to Vision Encoder")

    # ── Shift-blend dual-pass anti-grid (zero training cost) ─────────────
    # Runs the model twice (original + half-patch-shifted LQ) and averages
    # the un-shifted outputs. The patch grid seams fall at different pixel
    # positions in the two passes, so averaging cancels most of the grid.
    # Cost: 2× inference time per image.
    parser.add_argument("--shift_blend", action="store_true",
                        help="Enable dual-pass shift-blend to eliminate patch grid")
    parser.add_argument("--shift_blend_offset", type=int, default=16,
                        help="Pixel shift between the two passes (default: PATCH_SIZE/2 = 16)")

    # ── Layer-wise LoRA ablation (causal probing) ─────────────────────────
    # Zero out lora_B for the given decoder layer indices (comma-separated),
    # so their LoRA contribution is effectively removed. Use this to test
    # whether dropping specific layers' LoRA helps or hurts SR quality.
    parser.add_argument("--ablate_layers", type=str, default="7,2,15,17",
                        help="Comma-separated decoder layer indices to "
                             "ablate (zero out their LoRA), e.g. '31,32,33'. "
                             "Empty = no ablation (full LoRA, default).")

    args = parser.parse_args()

    args.weight_dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[args.weight_dtype]

    if args.ablate_layers.strip():
        args.ablate_layers = [int(x) for x in args.ablate_layers.split(",")]
    else:
        args.ablate_layers = []

    main(args)

