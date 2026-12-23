import sys
import glob
import os
import random
import torch
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as F
import numpy as np
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from dataset.realesrgan import RealESRGAN_degradation

class PairedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_txt_or_dir_paths, resolution, subsample_ratio=1, opt_name='params_realesrgan.yml'):
        super().__init__()
        self.resolution = resolution
        self.subsample_ratio = subsample_ratio
        self.degradation = RealESRGAN_degradation(device='cpu', resolution=resolution, opt_name=opt_name)
        self.crop_preproc = transforms.Compose([
            transforms.RandomCrop(
                (resolution, resolution), 
                pad_if_needed=True,
                padding_mode='reflect'
            ),
            transforms.Resize((resolution, resolution)),
            transforms.RandomHorizontalFlip(),
        ])
        # Separate storage: normal data vs over-represented paired data
        self.normal_list = []   # (gt_path, None) for synthetic datasets
        self.paired_list = []   # (gt_path, lq_path) for others
        for p in dataset_txt_or_dir_paths:
            if os.path.isdir(p):
                paths = glob.glob(f"{p}/*.png") + glob.glob(f"{p}/*.jpg") + glob.glob(f"{p}/*.jpeg")
                self.normal_list.extend([(gp, None) for gp in paths])
            elif os.path.splitext(p)[1] == ".txt":
                with open(p, 'r') as f:
                    lines = [line.strip() for line in f.readlines() if line.strip()]
                self.normal_list.extend([(gp, None) for gp in lines])
            else:
                raise ValueError(f"Unsupported path type: {p}. Expected either a directory or a .txt file")

        print(f"[Dataset] Normal samples: {len(self.normal_list)}")
        # Build initial gt_list with dynamic subsampling
        self.gt_list = []
        self.set_epoch(0)

    def set_epoch(self, epoch):
        """Resample paired data each epoch so all images are eventually seen."""
        if len(self.paired_list) > 0:
            sample_size = max(1, len(self.paired_list) // self.subsample_ratio)
            rng = random.Random(epoch)
            sampled_paired = rng.sample(self.paired_list, sample_size)
        else:
            sampled_paired = []
        self.gt_list = self.normal_list + sampled_paired
        random.shuffle(self.gt_list)

    def __len__(self):
        return len(self.gt_list)

    def __getitem__(self, idx):
        gt_path, lq_path = self.gt_list[idx]
        gt_img = Image.open(gt_path).convert('RGB')

        if lq_path is not None:
            # load paired LQ directly, no degradation
            lq_img = Image.open(lq_path).convert('RGB')
            # Resize both to target resolution
            gt_img = transforms.Resize((self.resolution, self.resolution))(gt_img)
            lq_img = transforms.Resize((self.resolution, self.resolution))(lq_img)
            # Apply same random horizontal flip to both
            if torch.rand(1).item() > 0.5:
                gt_img = F.hflip(gt_img)
                lq_img = F.hflip(lq_img)
            img_gt = F.to_tensor(gt_img)
            img_lq = F.to_tensor(lq_img)
        else:
            # Synthetic: use RealESRGAN degradation
            if 'FFHQ' in gt_path and self.resolution == 512:   
                gt_img = gt_img.resize((512, 512), Image.Resampling.LANCZOS)  
            gt_img = self.crop_preproc(gt_img)
            img_gt, img_lq = self.degradation.degrade_process(np.asarray(gt_img)/255., resize_bak=True)
            img_gt, img_lq = img_gt.squeeze(0), img_lq.squeeze(0)

        # input images scaled to -1,1
        img_gt = F.normalize(img_gt, mean=[0.5], std=[0.5])
        # output images scaled to -1,1
        img_lq = F.normalize(img_lq, mean=[0.5], std=[0.5])

        return img_lq, img_gt