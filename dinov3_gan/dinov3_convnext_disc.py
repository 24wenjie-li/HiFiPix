import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torch.nn.utils import spectral_norm
import sys, os
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

def DiffAugment(x, policy='', channels_first=True):
    if policy:
        if not channels_first:
            x = x.permute(0, 3, 1, 2)
        for p in policy.split(','):
            for f in AUGMENT_FNS[p]:
                x = f(x)
        if not channels_first:
            x = x.permute(0, 2, 3, 1)
        x = x.contiguous()
    return x


def rand_brightness(x):
    x = x + (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) - 0.5)
    return x


def rand_saturation(x):
    x_mean = x.mean(dim=1, keepdim=True)
    x = (x - x_mean) * (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) * 2) + x_mean
    return x


def rand_contrast(x):
    x_mean = x.mean(dim=[1, 2, 3], keepdim=True)
    x = (x - x_mean) * (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) + 0.5) + x_mean
    return x


def rand_translation(x, ratio=0.125):
    shift_x, shift_y = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
    translation_x = torch.randint(-shift_x, shift_x + 1, size=[x.size(0), 1, 1], device=x.device)
    translation_y = torch.randint(-shift_y, shift_y + 1, size=[x.size(0), 1, 1], device=x.device)
    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(x.size(2), dtype=torch.long, device=x.device),
        torch.arange(x.size(3), dtype=torch.long, device=x.device),
    )
    grid_x = torch.clamp(grid_x + translation_x + 1, 0, x.size(2) + 1)
    grid_y = torch.clamp(grid_y + translation_y + 1, 0, x.size(3) + 1)
    x_pad = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    x = x_pad.permute(0, 2, 3, 1).contiguous()[grid_batch, grid_x, grid_y].permute(0, 3, 1, 2)
    return x


def rand_cutout(x, ratio=0.5):
    cutout_size = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
    offset_x = torch.randint(0, x.size(2) + (1 - cutout_size[0] % 2), size=[x.size(0), 1, 1], device=x.device)
    offset_y = torch.randint(0, x.size(3) + (1 - cutout_size[1] % 2), size=[x.size(0), 1, 1], device=x.device)
    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(cutout_size[0], dtype=torch.long, device=x.device),
        torch.arange(cutout_size[1], dtype=torch.long, device=x.device),
    )
    grid_x = torch.clamp(grid_x + offset_x - cutout_size[0] // 2, min=0, max=x.size(2) - 1)
    grid_y = torch.clamp(grid_y + offset_y - cutout_size[1] // 2, min=0, max=x.size(3) - 1)
    mask = torch.ones(x.size(0), x.size(2), x.size(3), dtype=x.dtype, device=x.device)
    mask[grid_batch, grid_x, grid_y] = 0
    x = x * mask.unsqueeze(1)
    return x


AUGMENT_FNS = {
    'color': [rand_brightness, rand_saturation, rand_contrast],
    'translation': [rand_translation],
    'cutout': [rand_cutout],
}

class BlurPool(nn.Module):
    def __init__(self, channels, pad_type='reflect', filt_size=4, stride=2, pad_off=0):
        super(BlurPool, self).__init__()
        self.filt_size = filt_size
        self.pad_off = pad_off
        self.pad_sizes = [int(1.*(filt_size-1)/2), int(1.*(filt_size-1)/2), int(1.*(filt_size-1)/2), int(1.*(filt_size-1)/2)]
        self.pad_sizes = [pad_size+pad_off for pad_size in self.pad_sizes]
        self.stride = stride
        self.off = int((self.stride-1)/2.)
        self.channels = channels

        if(self.filt_size==1):
            a = np.array([1.,])
        elif(self.filt_size==2):
            a = np.array([1., 1.])
        elif(self.filt_size==3):
            a = np.array([1., 2., 1.])
        elif(self.filt_size==4):    
            a = np.array([1., 3., 3., 1.])
        elif(self.filt_size==5):    
            a = np.array([1., 4., 6., 4., 1.])
        elif(self.filt_size==6):    
            a = np.array([1., 5., 10., 10., 5., 1.])
        elif(self.filt_size==7):    
            a = np.array([1., 6., 15., 20., 15., 6., 1.])

        filt = torch.Tensor(a[:,None]*a[None,:])
        filt = filt/torch.sum(filt)
        self.register_buffer('filt', filt[None,None,:,:].repeat((self.channels,1,1,1)))

        self.pad = get_pad_layer(pad_type)(self.pad_sizes)

    def forward(self, inp):
        if(self.filt_size==1):
            if(self.pad_off==0):
                return inp[:,:,::self.stride,::self.stride]    
            else:
                return self.pad(inp)[:,:,::self.stride,::self.stride]
        else:
            return F.conv2d(self.pad(inp), self.filt, stride=self.stride, groups=inp.shape[1])

def get_pad_layer(pad_type):
    if(pad_type in ['refl','reflect']):
        PadLayer = nn.ReflectionPad2d
    elif(pad_type in ['repl','replicate']):
        PadLayer = nn.ReplicationPad2d
    elif(pad_type=='zero'):
        PadLayer = nn.ZeroPad2d
    else:
        print('Pad type [%s] not recognized'%pad_type)
    return PadLayer

# Copy from `https://github.com/facebookresearch/dinov3/blob/main/dinov3/models/convnext.py`
# convnext_sizes = {
#     "tiny": dict(
#         depths=[3, 3, 9, 3],
#         dims=[96, 192, 384, 768],
#     ),
#     "small": dict(
#         depths=[3, 3, 27, 3],
#         dims=[96, 192, 384, 768],
#     ),
#     "base": dict(
#         depths=[3, 3, 27, 3],
#         dims=[128, 256, 512, 1024],
#     ),
#     "large": dict(
#         depths=[3, 3, 27, 3],
#         dims=[192, 384, 768, 1536],
#     ),
# }
cur_path = "dinov3_gan"
class DINOv3ConvNeXt(torch.nn.Module):
    def __init__(self, dinov3_convnext_size):
        super().__init__()
        dinov3_convnext_weights = {
            'tiny': 'dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth',
            'small': 'dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth',
            'base': 'dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth',
            'large':'dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth',
        }
        assert dinov3_convnext_size in dinov3_convnext_weights.keys(), f'`dinov3_convnext_size` must be in {dinov3_convnext_weights.keys()}'
        self.model = torch.hub.load(
            repo_or_dir=f'{cur_path}/facebookresearch_dinov3_main', 
            model=f'dinov3_convnext_{dinov3_convnext_size}', 
            source='local',
            weights=f"{cur_path}/dinov3_weights/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth")  
        
        self.model.requires_grad_(False)
        self.model.eval()
        
        self.register_buffer(
            'mean', torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1)
        )
        self.register_buffer(
            'std', torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1)
        )
        self.chns = self.model.embed_dims
    
    def _get_intermediate_layers(self, x, nums_to_take=3):
        output = []
        for i in range(nums_to_take):
            x = self.model.downsample_layers[i](x)
            x = self.model.stages[i](x)
            output.append(x)    # B x C x H x W
        return output

    def forward(self, x):
        x = x * 0.5 + 0.5
        x = (x - self.mean) / self.std
        # we just use the first three layers
        feats = self._get_intermediate_layers(x)
        return feats

class MultiLevelConvNeXtDiscHead(nn.Module):
    def __init__(self, channels=[192, 384, 768], resolution=512):
        super().__init__()
        self.level = len(channels)
        self.decoders = nn.ModuleList([
            self._create_decoder(ch, *config) 
            for ch, config in zip(channels, self._get_configs(resolution))
        ])
    
    def _get_configs(self, resolution):
        if resolution == 1024:
            return [
                ([0.5, 1.0, 1.0, 1.0], [1, 2, 2, 2]),  
                ([0.5, 0.5, 1.0, 1.0], [1, 1, 2, 2]),  
                ([0.5, 0.5, 0.5, 1.0], [1, 1, 1, 2]) 
            ]  
        else:
            return [
                ([0.5, 1.0, 1.0], [2, 2, 2]),  
                ([0.5, 0.5, 1.0], [1, 2, 2]),  
                ([0.5, 0.5, 0.5], [1, 1, 2])   
            ]
        
    def _create_decoder(self, base_ch, ch_ratios, strides):
        layers = []
        cur_ch = base_ch
        
        for ratio, stride in zip(ch_ratios, strides):
            layers.extend([
                BlurPool(cur_ch, pad_type='zero'),
                spectral_norm(nn.Conv2d(cur_ch, int(cur_ch * ratio), 3, stride, 1)),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            cur_ch = int(cur_ch * ratio)
        
        layers.extend([
            BlurPool(cur_ch, pad_type='zero'),
            spectral_norm(nn.Conv2d(cur_ch, 1, 1))
        ])
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        return [dec(feat).squeeze(1) for dec, feat in zip(self.decoders, x)]

class MultiLevelBCELoss(torch.nn.Module):
    def __init__(self, alpha=1.):
        super().__init__()
        self.lossfn = nn.BCEWithLogitsLoss(reduction='none')
        self.alpha = alpha

    def forward(self, input, for_real=True, for_G=False):
        if for_G:
            for_real = True
        if for_real:
            target = self.alpha*torch.tensor(1.)
        else:
            target = torch.tensor(0.)

        loss = 0
        for _, each in enumerate(input):
            target_ = target.expand_as(each).to(each.device)
            loss_ = self.lossfn(each, target_)
            if len(loss_.size()) > 2:
                loss_ = loss_.mean([1, 2]).reshape(-1, 1)
            loss += loss_
        return loss

class Dinov3ConvNeXtDiscriminator(nn.Module):
    def __init__(self, dinov3_convnext_size, resolution, diffaug=True, diffaug_policy='color,translation,cutout'):
        super().__init__() 
        self.dinov3_convnext = DINOv3ConvNeXt(dinov3_convnext_size=dinov3_convnext_size)
        # we just use the first three layers
        self.decoders = MultiLevelConvNeXtDiscHead(self.dinov3_convnext.chns[:3], resolution)
        self.decoders.requires_grad_(True)
        self.decoders.train()
        self.lossfn = MultiLevelBCELoss(0.8)
        if diffaug:
            self.policy = diffaug_policy

    def forward(self, x, for_real=True, for_G=False):
        x = DiffAugment(x, self.policy)
        feats = self.dinov3_convnext(x)
        logits = self.decoders(feats)
        loss = self.lossfn(logits, for_real=for_real, for_G=for_G)
        return loss.mean()


#############################################################################
# Wavelet-Spectral Discriminator -- DINOv3-based
#############################################################################
#
# Motivation
# ----------
# Unlike `BoundarySpectralDiscriminator` which extracts narrow boundary strips
# and applies FFT, this discriminator performs a **full-image** Haar DWT on
# each DINOv3 feature level, keeping only the high-frequency sub-bands (LH,
# HL, HH) which capture edges / textures / artifacts, and feeds their
# concatenation through a lightweight PatchGAN head.
#
# Pipeline
# --------
#   1. Run the (frozen) DINOv3-ConvNeXt backbone, take the first 3
#      multi-scale feature maps (strides 4 / 8 / 16).
#   2. For EACH feature-map level, apply a 2-D Haar DWT (implemented as a
#      fixed depth-wise conv2d, no external library needed), producing
#      four quarter-resolution sub-bands: LL (low-freq), LH, HL, HH
#      (high-freq).
#   3. Concatenate the three high-frequency sub-bands [LH, HL, HH] along
#      the channel dimension -> [B, 3*C, h/2, w/2].
#   4. Feed through a fresh, trainable PatchGAN head (spectral-norm +
#      LeakyReLU) PER LEVEL. The DINOv3 backbone stays entirely frozen.
#############################################################################

class _HaarDWT2d(nn.Module):
    """
    Single-level 2-D Haar Discrete Wavelet Transform via fixed depth-wise
    conv2d. Input [B, C, H, W] (H, W must be even). Output four sub-bands
    each [B, C, H/2, W/2]: LL, LH, HL, HH.
    """
    def __init__(self):
        super().__init__()
        # Haar filters: shape [4, 1, 2, 2] applied depth-wise
        # Order: LL, LH, HL, HH
        ll = torch.tensor([[1, 1], [1, 1]], dtype=torch.float32) * 0.5
        lh = torch.tensor([[1, 1], [-1, -1]], dtype=torch.float32) * 0.5
        hl = torch.tensor([[1, -1], [1, -1]], dtype=torch.float32) * 0.5
        hh = torch.tensor([[1, -1], [-1, 1]], dtype=torch.float32) * 0.5
        # [4, 1, 2, 2]
        filt = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer('filt', filt)

    def forward(self, x: torch.Tensor):
        """
        x : [B, C, H, W]
        Returns: LL, LH, HL, HH each [B, C, H/2, W/2]
        """
        B, C, H, W = x.shape
        # Pad if needed to make H, W even
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
            H, W = x.shape[2], x.shape[3]

        # Expand filter to [4*C, 1, 2, 2] for depth-wise conv
        filt = self.filt.repeat(C, 1, 1, 1)  # [4*C, 1, 2, 2]
        out = F.conv2d(x, filt, stride=2, groups=C)  # [B, 4*C, H/2, W/2]

        # Split into 4 sub-bands along channel dim
        sub = out.chunk(4, dim=1)  # each [B, C, H/2, W/2]
        return sub  # (LL, LH, HL, HH)


class WaveletSpectralDiscriminator(nn.Module):
    """
    Full-image wavelet-domain PatchGAN discriminator on pretrained, frozen
    DINOv3-ConvNeXt feature maps with **cross-scale high-frequency injection**.

    At each feature level i, a Haar DWT is applied. The three high-freq
    sub-bands (LH, HL, HH) are **summed** (same channel count as level i),
    then passed through a lightweight learnable conv to align channels to
    level i+1, and **added** to level i+1's feature map before its own DWT.
    This cascades fine-grained high-frequency details from coarse to fine
    scales.

    Cross-scale transfer:
        Level 0: DWT(feat_0) -> sum(LH,HL,HH) -> conv_align_01 -> + feat_1
        Level 1: DWT(feat_1 + transferred) -> sum(LH,HL,HH) -> conv_align_12 -> + feat_2
        Level 2: DWT(feat_2 + transferred) -> sum(LH,HL,HH) -> head

    Args
    ----
    dinov3_convnext_size : passed to `DINOv3ConvNeXt` when no shared
                            backbone is supplied.
    shared_backbone       : an already-instantiated (frozen) `DINOv3ConvNeXt`
                            module. Pass the SAME instance used by
                            `Dinov3ConvNeXtDiscriminator.dinov3_convnext` to
                            avoid loading pretrained weights twice.
    """

    def __init__(self, dinov3_convnext_size: str = "large", shared_backbone=None):
        super().__init__()

        # Reuse a shared frozen DINOv3-ConvNeXt backbone if provided
        if shared_backbone is not None:
            self.dinov3_convnext = shared_backbone
        else:
            self.dinov3_convnext = DINOv3ConvNeXt(dinov3_convnext_size=dinov3_convnext_size)
        self.dinov3_convnext.requires_grad_(False)
        self.dinov3_convnext.eval()

        feat_chns = self.dinov3_convnext.chns[:3]  # e.g. [192, 384, 768]

        # Haar DWT (shared across levels, stateless)
        self.dwt = _HaarDWT2d()

        # Per-level PatchGAN heads.
        # All heads take C_i channels (same as feat).
        # When DWT is feasible: input = sum(LH, HL, HH) at half-res.
        # When DWT is skipped:  input = raw feat at full-res.
        self.heads = nn.ModuleList([
            self._make_head(ch) for ch in feat_chns
        ])

        # Cross-scale alignment convs: map summed high-freq from level i
        # (C_i channels) to level i+1 (C_{i+1} channels) via 1x1 conv.
        self.cross_convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(feat_chns[0], feat_chns[1], 1)),  # L0 -> L1
            spectral_norm(nn.Conv2d(feat_chns[1], feat_chns[2], 1)),  # L1 -> L2
        ])

        self.lossfn = nn.BCEWithLogitsLoss()

    @staticmethod
    def _make_head(in_ch: int) -> nn.Sequential:
        half_ch = max(in_ch // 2, 64)
        quarter_ch = max(in_ch // 4, 32)
        return nn.Sequential(
            spectral_norm(nn.Conv2d(3 * in_ch, half_ch, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(3 * half_ch, half_ch, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(3 * half_ch, quarter_ch, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(3 * quarter_ch, 1, 3, 1, 1)),
        )

    def forward(self, x: torch.Tensor, for_real: bool = True, for_G: bool = False):
        """
        x : [B, 3, H, W] in [-1, 1] (pred or target image)

        Runs the frozen DINOv3-ConvNeXt backbone, applies Haar DWT on each
        of the first 3 feature levels with cross-scale high-frequency
        injection, and passes through per-level PatchGAN heads.
        """
        feats = self.dinov3_convnext(x.clone())  # 3x [B, C_i, h_i, w_i]
        feats = [f.clone() for f in feats]  # allow in-place addition

        losses = []
        transferred = None  # high-freq signal from previous level

        for i, (feat, head) in enumerate(zip(feats, self.heads)):
            # Inject cross-scale high-frequency detail from previous level
            if transferred is not None:
                feat = feat + transferred

            # Stage 1: DWT on raw feature -> cat high-freq sub-bands
            LL, LH, HL, HH = self.dwt(feat)
            head_input = torch.cat([LH, HL, HH], dim=1)  # [B, 3*C, h/2, w/2]
            
            # Save Stage 1 DWT output for cross-scale transfer
            # Stage 1 DWT output size = next level feature size
            stage1_hf_sum = LH + HL + HH  # [B, C_i, h_i/2, w_i/2]

            # head (stride=1) -> DWT -> conv(stride=1) -> DWT -> conv(stride=1) -> DWT -> conv(stride=1)
            head_dtype = next(head.parameters()).dtype
            x = head_input.to(head_dtype)
            
            # Stage 1 conv
            x = head[0](x)  # conv + leakyrelu
            x = head[1](x)
            
            # Stage 2: DWT + conv
            LL, LH, HL, HH = self.dwt(x)
            x = torch.cat([LH, HL, HH], dim=1)  # [B, 3*half_ch, h/4, w/4]
            x = head[2](x)  # conv + leakyrelu
            x = head[3](x)
            
            # Stage 3: DWT + conv
            LL, LH, HL, HH = self.dwt(x)
            x = torch.cat([LH, HL, HH], dim=1)  # [B, 3*half_ch, h/8, w/8]
            x = head[4](x)  # conv + leakyrelu
            x = head[5](x)
            
            # Stage 4: DWT + conv
            LL, LH, HL, HH = self.dwt(x)
            x = torch.cat([LH, HL, HH], dim=1)  # [B, 3*quarter_ch, h/16, w/16]
            logit_map = head[6](x)  # final conv

            if for_G:
                target = torch.ones_like(logit_map)
            else:
                target = torch.ones_like(logit_map) if for_real else torch.zeros_like(logit_map)
            losses.append(self.lossfn(logit_map, target))

            # --- Cross-scale transfer to next level ---
            # Use Stage 1 DWT output (size matches next level feature)
            if i < len(feats) - 1:
                transferred = self.cross_convs[i](stage1_hf_sum)  # [B, C_{i+1}, h_{i+1}, w_{i+1}]
            else:
                transferred = None

        if not losses:
            return x.sum() * 0.0
        return torch.stack(losses).mean()

#############################################################################
# End of Wavelet-Spectral Discriminator
#############################################################################
    