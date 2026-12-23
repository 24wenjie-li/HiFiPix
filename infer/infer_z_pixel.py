import sys
import os
import glob
import math
import time
import argparse
from typing import Callable

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as F
from tqdm import tqdm
from peft import PeftModel

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

from infer.wavelet_color_fix import adain_color_fix, wavelet_color_fix

L2P_PATCH_SIZE = 16


def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(
    x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15
) -> Callable[[float], float]:
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def get_schedule(num_steps, image_seq_len, base_shift=0.5, max_shift=1.15, shift=True):
    timesteps = torch.linspace(1, 0, num_steps + 1)
    if shift:
        mu = get_lin_function(y1=base_shift, y2=max_shift)(image_seq_len)
        timesteps = time_shift(mu, 1.0, timesteps)
    return timesteps.tolist()


def get_l2p_setting_timesteps(n=999, resolution=1024):
    image_seq_len = (resolution // L2P_PATCH_SIZE) ** 2
    return get_schedule(n, image_seq_len, shift=True)


def load_l2p_dit(l2p_code_path, l2p_weight_path, l2p_repo_id, l2p_weight_filename, weight_dtype):
    from safetensors.torch import load_file
    if l2p_code_path not in sys.path:
        sys.path.insert(0, l2p_code_path)
    from diffsynth.models.z_image_dit_L2P import ZImageDiT

    if l2p_weight_path and os.path.isfile(l2p_weight_path):
        weight_path = l2p_weight_path
    else:
        from huggingface_hub import hf_hub_download
        weight_path = hf_hub_download(repo_id=l2p_repo_id, filename=l2p_weight_filename)
    print(f"Loading L2P DiT weights from {weight_path}")

    with torch.device("meta"):
        dit = ZImageDiT()
    state_dict = load_file(weight_path, device="cpu")
    state_dict = {k: v.to(weight_dtype) for k, v in state_dict.items()}
    missing, unexpected = dit.load_state_dict(state_dict, strict=False, assign=True)
    if len(missing) > 0:
        raise RuntimeError(f"Missing keys when loading L2P DiT: {missing[:20]} (total {len(missing)})")
    if len(unexpected) > 0:
        print(f"[warn] unexpected keys ignored: {unexpected[:20]} (total {len(unexpected)})")
    return dit


class Z_Pixel_Infer(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.device = args.device
        self.weight_dtype = args.weight_dtype
        self.mid_timestep = args.mid_timestep
        self.resolution = args.process_size

        dit = load_l2p_dit(
            args.l2p_code_path, args.l2p_weight_path, args.l2p_repo_id,
            args.l2p_weight_filename, self.weight_dtype,
        )
        dit.requires_grad_(False)

        print("Loading adapter...")
        dit = PeftModel.from_pretrained(
            dit, os.path.join(args.lora_path, "z_adapter"), is_trainable=False
        )
        dit = dit.merge_and_unload()
        dit.to(device=self.device, dtype=self.weight_dtype)
        dit.eval()
        self.dit = dit

        timesteps = get_l2p_setting_timesteps(resolution=self.resolution)
        self.sigma_t = timesteps[-(self.mid_timestep + 1)]
        print(f"Current mid-timestep: {self.mid_timestep}, sigma_t: {self.sigma_t:.4f}")

    def _gaussian_weights(self, tile_h, tile_w):
        var = 0.01
        xm = (tile_w - 1) / 2
        ym = (tile_h - 1) / 2
        xs = [math.exp(-(x - xm) ** 2 / (tile_w * tile_w) / (2 * var)) for x in range(tile_w)]
        ys = [math.exp(-(y - ym) ** 2 / (tile_h * tile_h) / (2 * var)) for y in range(tile_h)]
        w = np.outer(ys, xs)
        return torch.tensor(w, device=self.device, dtype=torch.float32)[None, None]

    def _model_out(self, x, prompt_embed_single):
        # x: (B, 3, H, W) pixels in [-1, 1]
        bsz = x.shape[0]
        timestep_input = torch.full(
            (bsz,), 1.0 - self.sigma_t, device=x.device, dtype=self.weight_dtype
        )
        x_list = list(x.to(self.weight_dtype).unsqueeze(2).unbind(dim=0))
        cap_feats = [prompt_embed_single] * bsz
        out_list = self.dit(
            x_list, timestep_input, cap_feats,
            patch_size=L2P_PATCH_SIZE, f_patch_size=1,
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
        )[0]
        return torch.stack(out_list, dim=0).squeeze(2).float()

    @staticmethod
    def _positions(total, tile, stride):
        if total <= tile:
            return [0]
        pos = list(range(0, total - tile, stride))
        pos.append(total - tile)
        return pos

    @torch.no_grad()
    def forward(self, lq_img, prompt_embed_single, tile_size, tile_overlap):
        torch.cuda.synchronize()
        start = time.time()
        lq = lq_img.float()
        _, _, h, w = lq.shape
        tile_h = min(tile_size, h)
        tile_w = min(tile_size, w)

        if h <= tile_size and w <= tile_size:
            out = self._model_out(lq, prompt_embed_single)
        else:
            stride = max(L2P_PATCH_SIZE, (tile_size - tile_overlap) // L2P_PATCH_SIZE * L2P_PATCH_SIZE)
            ys = self._positions(h, tile_h, stride)
            xs = self._positions(w, tile_w, stride)
            weights = self._gaussian_weights(tile_h, tile_w)
            out = torch.zeros_like(lq)
            contrib = torch.zeros_like(lq)
            for y in ys:
                for x in xs:
                    tile = lq[:, :, y:y + tile_h, x:x + tile_w]
                    tile_out = self._model_out(tile, prompt_embed_single)
                    out[:, :, y:y + tile_h, x:x + tile_w] += tile_out * weights
                    contrib[:, :, y:y + tile_h, x:x + tile_w] += weights
            out = out / contrib

        pred_img = lq + self.sigma_t * out
        torch.cuda.synchronize()
        t = time.time() - start
        print(f"Inference time per image: {t}s")
        return pred_img, t


def main(args):
    zimage = Z_Pixel_Infer(args)

    from diffusers import ZImagePipeline
    from diffusers.training_utils import free_memory
    text_pipe = ZImagePipeline.from_pretrained(
        args.zimage_path, transformer=None, vae=None, torch_dtype=args.weight_dtype
    ).to("cuda")
    with torch.no_grad():
        embeds = text_pipe._encode_prompt([args.prompt], device="cuda")
    prompt_embed_single = embeds[0].to(args.weight_dtype)
    text_pipe = text_pipe.to("cpu")
    del text_pipe
    free_memory()

    if ".txt" in args.input_image:
        with open(args.input_image, 'r') as f:
            image_names = [l.strip() for l in f.readlines() if l.strip()]
    elif os.path.isdir(args.input_image):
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
        new_width = input_image.width - input_image.width % L2P_PATCH_SIZE
        new_height = input_image.height - input_image.height % L2P_PATCH_SIZE
        input_image = input_image.resize((new_width, new_height), Image.LANCZOS)
        bname = os.path.basename(image_name).split('.')[0] + ".png"

        tile_size = args.process_size
        tile_overlap = tile_size // 2

        lq_img = F.to_tensor(input_image).unsqueeze(0).to(device=args.device) * 2 - 1
        output_image, t = zimage(lq_img, prompt_embed_single, tile_size, tile_overlap)
        total_time += t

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

    print(f"Average inference time: {total_time / len(image_names)}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Z (L2P pixel) Inference Script")
    parser.add_argument("--input_image", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True,
                        help="weight-xxx dir containing the z_adapter subfolder")
    parser.add_argument("--zimage_path", type=str, default="Tongyi-MAI/Z-Image-Turbo",
                        help="Z-Image-Turbo path, only used for the text encoder")
    parser.add_argument("--l2p_code_path", type=str,
                        default="/data/juicefs_sharing_data/T2I-L2P")
    parser.add_argument("--l2p_repo_id", type=str, default="zhen-nan/L2P")
    parser.add_argument("--l2p_weight_filename", type=str, default="model-1k-merge.safetensors")
    parser.add_argument("--l2p_weight_path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--process_size", type=int, default=1024)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--align_method", type=str, default="adain",
                        choices=["wavelet", "adain", "nofix"])
    parser.add_argument("--weight_dtype", type=str, default="bf16",
                        choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--mid_timestep", type=int, default=384)

    args = parser.parse_args()
    args.weight_dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[args.weight_dtype]
    main(args)
