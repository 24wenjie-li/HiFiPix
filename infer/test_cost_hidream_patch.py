#!/usr/bin/env python
# coding=utf-8
"""
HiDream-O1 SR: cost profiling script.

Measures:
  1) Trainable parameters (all LoRA params, WITHOUT --ablate_layers, since
     zeroed lora_B layers are still-untrained / removed capacity).
  2) Total parameters used at inference. Because --sr_prompt is FIXED, the
     text embedding path can be pre-computed offline, so the text-token
     embedding (and lm_head) are excluded from the deployed parameter count.
     The Vision Encoder is excluded too unless --use_vlm_ref is set.
  3) Peak GPU memory + latency of a single forward pass.

Usage example is at the bottom of this file.
"""

import sys
import os
import argparse
import time

import torch

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

from infer.infer_hidream_patch import (  # noqa: E402
    HiDream_O1_Infer,
    PATCH_SIZE,
)


# ---------------------------------------------------------------------------
# Parameter accounting
# ---------------------------------------------------------------------------

def human(n):
    for unit in ["", "K", "M", "B"]:
        if abs(n) < 1000.0:
            return f"{n:.2f}{unit}"
        n /= 1000.0
    return f"{n:.2f}T"


def is_lora_param(name: str) -> bool:
    return ("lora_A" in name) or ("lora_B" in name) or ("lora_embedding" in name)


def is_text_embedding_param(name: str) -> bool:
    """Text-side token embedding / output head.

    sr_prompt is fixed, so its embedding can be cached offline; the model
    never generates text, so lm_head is unused as well.
    """
    keys = ("embed_tokens", "lm_head")
    return any(k in name for k in keys)


def is_vision_encoder_param(name: str) -> bool:
    """Qwen3-VL vision tower (only used when use_vlm_ref=True)."""
    keys = ("visual.", "vision_tower", "vision_model")
    return any(k in name for k in keys)


def count_params(model, exclude_vision: bool):
    stats = {
        "all": 0,
        "lora": 0,
        "text_embed": 0,
        "vision": 0,
        "deployed": 0,   # total params actually needed at inference
    }
    for name, p in model.named_parameters():
        n = p.numel()
        stats["all"] += n

        if is_lora_param(name):
            stats["lora"] += n

        if is_text_embedding_param(name):
            stats["text_embed"] += n
            continue  # excluded from deployed count

        if is_vision_encoder_param(name):
            stats["vision"] += n
            if exclude_vision:
                continue

        stats["deployed"] += n

    return stats


def param_bytes(model, exclude_vision: bool):
    total = 0
    for name, p in model.named_parameters():
        if is_text_embedding_param(name):
            continue
        if exclude_vision and is_vision_encoder_param(name):
            continue
        total += p.numel() * p.element_size()
    for name, b in model.named_buffers():
        total += b.numel() * b.element_size()
    return total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = args.device

    # NOTE: ablate_layers is intentionally forced to [] — zeroed lora_B layers
    # contribute no trained capacity, so they must not be excluded here.
    hidream = HiDream_O1_Infer(
        hidream_o1_src=args.hidream_o1_src,
        hidream_o1_model_path=args.hidream_o1_model_path,
        lora_path=args.lora_path,
        device=device,
        weight_dtype=args.weight_dtype,
        t_pixeldit=args.t_pixeldit,
        resolution=args.process_size,
        sr_prompt=args.sr_prompt,
        use_flash_attn=args.use_flash_attn,
        use_lq_ref=args.use_lq_ref,
        lq_ref_shift=args.lq_ref_shift,
        use_vlm_ref=args.use_vlm_ref,
        vlm_cond_size=args.vlm_cond_size,
        shift_blend=False,
        shift_blend_offset=16,
        ablate_layers=[],
    )

    model = hidream.model
    exclude_vision = not args.use_vlm_ref

    stats = count_params(model, exclude_vision=exclude_vision)
    weight_bytes = param_bytes(model, exclude_vision=exclude_vision)

    print("\n" + "=" * 68)
    print("Parameter statistics")
    print("=" * 68)
    print(f"Trainable (LoRA, no ablation)   : {stats['lora']:>15,}  ({human(stats['lora'])})")
    print(f"Raw total (incl. everything)    : {stats['all']:>15,}  ({human(stats['all'])})")
    print(f"  - text embedding / lm_head    : {stats['text_embed']:>15,}  ({human(stats['text_embed'])})  [excluded: sr_prompt is fixed]")
    print(f"  - vision encoder              : {stats['vision']:>15,}  ({human(stats['vision'])})"
          f"  [{'excluded' if exclude_vision else 'included'}]")
    print(f"Deployed total (counted)        : {stats['deployed']:>15,}  ({human(stats['deployed'])})")
    if stats["deployed"] > 0:
        ratio = 100.0 * stats["lora"] / stats["deployed"]
        print(f"Trainable / Deployed ratio      : {ratio:.4f} %")
    print(f"Deployed weight memory          : {weight_bytes / 1024 / 1024:.2f} MB "
          f"({weight_bytes / 1024 / 1024 / 1024:.3f} GB)")

    # ── Latency / peak GPU memory ────────────────────────────────────────
    res = args.process_size
    assert res % PATCH_SIZE == 0, f"process_size must be a multiple of {PATCH_SIZE}"

    lq_img = torch.randn(1, 3, res, res, device=device, dtype=args.weight_dtype).clamp(-1, 1)

    print("\n" + "=" * 68)
    print(f"Inference cost @ {res}x{res}, dtype={args.weight_dtype}, "
          f"use_vlm_ref={args.use_vlm_ref}, use_lq_ref={args.use_lq_ref}")
    print("=" * 68)

    # warmup
    with torch.no_grad():
        for _ in range(args.warmup):
            _ = hidream._inference_single(lq_img)
    torch.cuda.synchronize()

    times = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(args.repeat):
        ### Test the inference time and GPU memory
        torch.cuda.synchronize()
        start = time.time()

        with torch.no_grad():
            output = hidream._inference_single(lq_img)

        torch.cuda.synchronize()
        end = time.time()
        times.append(end - start)

    used_memory = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()

    avg = sum(times) / len(times)
    print(f"Output shape                    : {tuple(output.shape)}")
    print(f"Time cost (avg of {args.repeat})           : {avg * 1000:.4f} ms")
    print(f"Time cost (min)                 : {min(times) * 1000:.4f} ms")
    print(f"GPU memory (peak allocated)     : {used_memory / 1024 / 1024:.4f} MB "
          f"({used_memory / 1024 / 1024 / 1024:.3f} GB)")
    print(f"GPU memory (peak reserved)      : {reserved / 1024 / 1024:.4f} MB "
          f"({reserved / 1024 / 1024 / 1024:.3f} GB)")
    activation = max(0, used_memory - weight_bytes)
    print(f"Activation memory (approx.)     : {activation / 1024 / 1024:.4f} MB")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OMGSR-HiDream-O1 cost profiling")

    parser.add_argument("--hidream_o1_src", type=str, required=True)
    parser.add_argument("--hidream_o1_model_path", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True)

    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--process_size", type=int, default=1024)
    parser.add_argument("--weight_dtype", type=str, default="bf16",
                        choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--t_pixeldit", type=float, default=0.5)
    parser.add_argument("--sr_prompt", type=str,
                        default="Enhance this image to high quality with sharp details and natural textures")
    parser.add_argument("--use_flash_attn", action="store_true")

    parser.add_argument("--use_lq_ref", action="store_true")
    parser.add_argument("--lq_ref_shift", type=int, default=0)
    parser.add_argument("--use_vlm_ref", action="store_true")
    parser.add_argument("--vlm_cond_size", type=int, default=384)

    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)

    args = parser.parse_args()

    args.weight_dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[args.weight_dtype]

    main(args)

