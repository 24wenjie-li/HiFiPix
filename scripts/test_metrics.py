# Image Quality Assessment Script
# Evaluates metrics like PSNR, SSIM, LPIPS, DISTS, and various NR/FR metrics.
# FID computed via pyiqa at directory level.
# When --gt_imgs is not provided, only NR (no-reference) metrics are computed.

import os
import ssl
import sys
import glob
import argparse
import logging
from datetime import datetime
import time

import cv2
import numpy as np
import torch
from torchvision import transforms

# Bypass SSL certificate verification for model downloads (e.g. pyiqa pretrained weights)
ssl._create_default_https_context = ssl._create_unverified_context

import pyiqa


def img2tensor(imgs, bgr2rgb=True, float32=True):
    """Numpy array to tensor."""

    def _totensor(img, bgr2rgb, float32):
        if img.shape[2] == 3 and bgr2rgb:
            if img.dtype == 'float64':
                img = img.astype('float32')
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img.transpose(2, 0, 1))
        if float32:
            img = img.float()
        return img

    if isinstance(imgs, list):
        return [_totensor(img, bgr2rgb, float32) for img in imgs]
    else:
        return _totensor(imgs, bgr2rgb, float32)


def get_timestamp():
    """Returns the current timestamp in a specific format."""
    return datetime.now().strftime('%y%m%d-%H%M%S')


def list_images(directory, extensions=('.png', '.jpg', '.jpeg')):
    """Return a sorted, de-duplicated list of image paths in `directory`.

    Supports PNG/JPG/JPEG (case-insensitive). The output order is sorted
    alphabetically so that SR and GT files can be paired by index reliably.
    """
    paths = set()
    for ext in extensions:
        patterns = [f'*{ext}', f'*{ext.upper()}']
        for pat in patterns:
            paths.update(glob.glob(os.path.join(directory, pat)))
    return sorted(paths)


def setup_logger(logger_name, root, phase, level=logging.INFO, screen=False, tofile=False):
    """Sets up a logger with specified configurations."""
    logger = logging.getLogger(logger_name)
    
    # Clear existing handlers to avoid duplicate logging
    if logger.handlers:
        logger.handlers.clear()
    
    formatter = logging.Formatter(
        fmt='%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s',
        datefmt='%y-%m-%d %H:%M:%S'
    )
    logger.setLevel(level)
    logger.propagate = False

    if tofile:
        log_file = os.path.join(root, f"{phase}_{get_timestamp()}.log")
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    if screen:
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(sh)


def dict2str(opt, indent=1):
    """Converts a dictionary to a formatted string for logging."""
    msg = ''
    for k, v in opt.items():
        if isinstance(v, dict):
            msg += ' ' * (indent * 2) + f"{k}:[\n"
            msg += dict2str(v, indent + 1)
            msg += ' ' * (indent * 2) + "]\n"
        else:
            msg += ' ' * (indent * 2) + f"{k}: {v}\n"
    return msg


# =============================================================================
# Main Function
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Image Quality Assessment Script")

    parser.add_argument(
        "--inp_imgs",
        nargs="+",
        required=True,
        help="Path(s) to the input (SR) images directories."
    )

    parser.add_argument(
        "--gt_imgs",
        nargs="+",
        default=None,
        help="Path(s) to the ground truth (GT) image directories. If not provided, only NR metrics will be computed."
    )

    parser.add_argument(
        "--log",
        type=str,
        required=True,
        help="Directory path to save the log files."
    )

    parser.add_argument(
        "--log_name",
        type=str,
        default='METRICS',
        help="Base name for the log files."
    )

    parser.add_argument(
        "--resize_to",
        type=int,
        default=0,
        help="Force resize both GT and SR images to this size before computing metrics (0 = disabled, use original size). Default: 0 (off)."
    )

    args = parser.parse_args()

    # Determine whether GT is available
    no_gt = args.gt_imgs is None

    # Set device
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Create log directory if it doesn't exist
    os.makedirs(args.log, exist_ok=True)

    # Initialize logger
    try:
        args.log_name = args.inp_imgs[0].split('/')[8]
    except IndexError:
        args.log_name = 'METRICS'
    setup_logger('base', args.log, f'test_{args.log_name}', level=logging.INFO, screen=True, tofile=True)
    logger = logging.getLogger('base')
    logger.info("===== Configuration =====")
    logger.info(dict2str(vars(args)))
    if no_gt:
        logger.info("No GT images provided — only NR metrics will be computed.")
    if args.resize_to > 0:
        logger.info(f"Resize enabled: images will be resized to {args.resize_to}x{args.resize_to}")
    logger.info("==========================\n")

    # -------------------------------------------------------------------------
    # Initialize IQA metrics
    # -------------------------------------------------------------------------
    logger.info("Initializing IQA metrics...")

    # FR metrics (pyiqa, per-image)
    fr_metrics_cfg = {
        'PSNR':     dict(metric_name='psnr',     extra=dict(test_y_channel=True, color_space='ycbcr')),
        'SSIM':     dict(metric_name='ssim',     extra=dict(test_y_channel=True, color_space='ycbcr')),
        'MS-SSIM':  dict(metric_name='ms_ssim',  extra={}),
        'LPIPS':    dict(metric_name='lpips',    extra={}),
        'DISTS':    dict(metric_name='dists',    extra={}),
        'VIF':      dict(metric_name='vif',      extra={}),
        'TOPIQ-FR': dict(metric_name='topiq_fr', extra={}),
        'AFINE-FR': dict(metric_name='afine_fr', extra={}),
        'AFINE-ALL': dict(metric_name='afine_all_scale', extra={}),
    }

    # NR metrics (pyiqa, per-image)
    nr_metrics_cfg = {
        'BRISQUE':  dict(metric_name='brisque',      extra={}),
        'NIQE':     dict(metric_name='niqe',         extra={}),
        'CLIPIQA':  dict(metric_name='clipiqa',      extra={}),
        'CLIPIQA+': dict(metric_name='clipiqa+',     extra={}),
        'MUSIQ':    dict(metric_name='musiq',        extra={}),
        'MANIQA':   dict(metric_name='maniqa-pipal', extra={}),
        'TOPIQ-NR': dict(metric_name='topiq_nr',     extra={}),
        'HyperIQA': dict(metric_name='hyperiqa',     extra={}),
        'Q-Align':  dict(metric_name='qalign',       extra={}),
        'AFINE-NR': dict(metric_name='afine_nr',     extra={}),
        'LIQE':     dict(metric_name='liqe',         extra={}),
    }

    # Metric direction: True = higher is better (↑), False = lower is better (↓)
    METRIC_DIRECTION = {
        'PSNR':      True,
        'SSIM':      True,
        'MS-SSIM':   True,
        'LPIPS':     False,
        'DISTS':     False,
        'VIF':       True,
        'TOPIQ-FR':  True,
        'BRISQUE':   False,
        'NIQE':      False,
        'CLIPIQA':   True,
        'CLIPIQA+':  True,
        'MUSIQ':     True,
        'MANIQA':    True,
        'TOPIQ-NR':  True,
        'HyperIQA':  True,
        'AFINE-FR':  False,
        'AFINE-ALL': False,
        'AFINE-NR':  False,
        'Q-Align':   True,
        'LIQE':      True,
        'FID':       False,
    }

    # Initialize pyiqa FR metrics (skip when no GT)
    fr_metrics = {}
    if not no_gt:
        for display_name, cfg in fr_metrics_cfg.items():
            try:
                if cfg['extra']:
                    m = pyiqa.create_metric(cfg['metric_name'], device=device, **cfg['extra'])
                else:
                    m = pyiqa.create_metric(cfg['metric_name'], device=device)
                fr_metrics[display_name] = m
                logger.info(f"  [OK] FR metric (pyiqa): {display_name} ({cfg['metric_name']})")
            except Exception as e:
                logger.warning(f"  [SKIP] FR metric {display_name} ({cfg['metric_name']}): {e}")
    else:
        logger.info("  Skipping FR metrics (no GT provided).")

    # Initialize pyiqa NR metrics
    nr_metrics = {}
    for display_name, cfg in nr_metrics_cfg.items():
        try:
            if cfg['extra']:
                m = pyiqa.create_metric(cfg['metric_name'], device=device, **cfg['extra'])
            else:
                m = pyiqa.create_metric(cfg['metric_name'], device=device)
            nr_metrics[display_name] = m
            logger.info(f"  [OK] NR metric (pyiqa): {display_name} ({cfg['metric_name']})")
        except Exception as e:
            logger.warning(f"  [SKIP] NR metric {display_name} ({cfg['metric_name']}): {e}")

    # Initialize FID (directory-level metric via pyiqa, skip when no GT)
    fid_metric = None
    if not no_gt:
        try:
            fid_metric = pyiqa.create_metric('fid', device=device)
            logger.info(f"  [OK] FID (pyiqa, directory-level)")
        except Exception as e:
            logger.warning(f"  [SKIP] FID (pyiqa): {e}")
    else:
        logger.info("  Skipping FID (no GT provided).")

    logger.info("IQA metrics initialized.\n")

    # All metric names (per-image + directory-level)
    if no_gt:
        per_image_metric_names = list(nr_metrics.keys())
        dir_level_metric_names = []
    else:
        per_image_metric_names = list(fr_metrics.keys()) + list(nr_metrics.keys())
        dir_level_metric_names = ['FID']
    all_metric_names = per_image_metric_names + dir_level_metric_names

    # Validate input directories
    if not no_gt:
        if len(args.inp_imgs) != len(args.gt_imgs):
            logger.error("The number of input image directories and GT image directories must be the same.")
            sys.exit(1)

    init_imgs_names = []
    for dir_idx, init_dir in enumerate(args.inp_imgs):
        img_sr_list = list_images(init_dir)
        dir_name = os.path.basename(os.path.normpath(init_dir))
        init_imgs_names.append(dir_name)

        if no_gt:
            logger.info(f"Directory [{dir_name}]: {len(img_sr_list)} SR images (no GT).")
        else:
            gt_dir = args.gt_imgs[dir_idx]
            img_gt_list = list_images(gt_dir)
            logger.info(f"Directory [{dir_name}]: {len(img_gt_list)} GT images vs {len(img_sr_list)} SR images.")
            assert len(img_gt_list) == len(img_sr_list), f"Mismatch in number of images for directory: {dir_name}"

    logger.info("\n===== Starting Evaluation =====\n")

    # -------------------------------------------------------------------------
    # Iterate over each directory
    # -------------------------------------------------------------------------
    for dir_idx, init_dir in enumerate(args.inp_imgs):
        img_sr_list = list_images(init_dir)
        dir_name = init_imgs_names[dir_idx]

        if not no_gt:
            gt_dir = args.gt_imgs[dir_idx]
            img_gt_list = list_images(gt_dir)

        # Initialize accumulators for average metrics
        metrics_accum = {name: 0.0 for name in all_metric_names}
        metrics_count = {name: 0 for name in all_metric_names}

        logger.info(f"Testing Directory: [{dir_name}]")

        # Iterate over each image
        for img_idx, sr_path in enumerate(img_sr_list):
            img_name = os.path.basename(sr_path)

            start_time = time.time()

            # Read SR image
            sr_img = cv2.imread(sr_path, cv2.IMREAD_COLOR)

            if sr_img is None:
                logger.warning(f"SR image read failed for {img_name}. Skipping.")
                continue

            # Read GT image (if available)
            gt_img = None
            gt_tensor = None
            if not no_gt:
                gt_path = img_gt_list[img_idx]
                gt_img = cv2.imread(gt_path, cv2.IMREAD_COLOR)
                if gt_img is None:
                    logger.warning(f"GT image read failed for {img_name}. Skipping.")
                    continue

            # Resize images to the specified size
            if args.resize_to > 0:
                sr_img = cv2.resize(sr_img, (args.resize_to, args.resize_to), interpolation=cv2.INTER_LANCZOS4)
                if not no_gt and gt_img is not None:
                    gt_img = cv2.resize(gt_img, (args.resize_to, args.resize_to), interpolation=cv2.INTER_LANCZOS4)

            sr_tensor = img2tensor(sr_img, bgr2rgb=True, float32=True).unsqueeze(0).to(device).contiguous() / 255.0
            if not no_gt and gt_img is not None:
                gt_tensor = img2tensor(gt_img, bgr2rgb=True, float32=True).unsqueeze(0).to(device).contiguous() / 255.0

            # Compute per-image pyiqa metrics
            # Use .clone() to prevent in-place modification by one metric
            # (e.g., AFINE normalizes [0,1] → [-1,1]) from corrupting the
            # shared tensor for subsequent metrics.
            metrics = {}
            with torch.no_grad():
                # FR metrics (only when GT is available)
                if not no_gt and gt_tensor is not None:
                    for name, metric in fr_metrics.items():
                        try:
                            metrics[name] = metric(sr_tensor.clone(), gt_tensor.clone()).item()
                        except Exception as e:
                            logger.warning(f"FR metric {name} failed on {img_name}: {e}")
                            metrics[name] = float('nan')

                # NR metrics (always computed)
                for name, metric in nr_metrics.items():
                    try:
                        metrics[name] = metric(sr_tensor.clone()).item()
                    except Exception as e:
                        logger.warning(f"NR metric {name} failed on {img_name}: {e}")
                        metrics[name] = float('nan')

            # Accumulate metrics (skip nan)
            for name, val in metrics.items():
                if not np.isnan(val):
                    metrics_accum[name] += val
                    metrics_count[name] += 1

            # Calculate runtime
            end_time = time.time()
            runtime = end_time - start_time

            # Log per-image metrics and runtime
            metrics_str = "; ".join([f"{k}: {v:.6f}" for k, v in metrics.items()])
            logger.info(f"{dir_name}/{img_name} | {metrics_str} | Runtime: {runtime:.2f} sec")

        # Compute FID at directory level (only when GT is available)
        if not no_gt:
            fid_score = float('nan')
            if fid_metric is not None:
                logger.info(f"Computing FID for [{dir_name}]...")
                try:
                    fid_score = fid_metric(init_dir, gt_dir).item()
                except Exception as e:
                    logger.warning(f"FID computation failed for [{dir_name}]: {e}")
                metrics_accum['FID'] = fid_score
                metrics_count['FID'] = 1
                logger.info(f"FID for [{dir_name}]: {fid_score:.4f}")

        # Compute average metrics
        avg_metrics = {}
        for name in all_metric_names:
            cnt = metrics_count.get(name, 0)
            avg_metrics[name] = round(metrics_accum.get(name, 0.0) / cnt, 4) if cnt > 0 else float('nan')

        # Log average metrics for the directory (with direction arrows)
        # ANSI color codes
        C_RESET  = "\033[0m"
        C_BOLD   = "\033[1m"
        C_CYAN   = "\033[96m"
        C_YELLOW = "\033[93m"
        C_GREEN  = "\033[92m"
        C_RED    = "\033[91m"
        C_WHITE  = "\033[97m"
        C_DIM    = "\033[2m"

        sep = f"{C_DIM}{'─'*42}{C_RESET}"

        print(f"\n{C_BOLD}{C_CYAN}{'═'*42}{C_RESET}")
        print(f"{C_BOLD}{C_CYAN}  Average Metrics for [{dir_name}]{C_RESET}")
        print(f"{C_BOLD}{C_CYAN}{'═'*42}{C_RESET}")

        # Group metrics by type for organized output
        fr_metric_list   = [n for n in fr_metrics.keys()   if n in avg_metrics]
        nr_metric_list   = [n for n in nr_metrics.keys()   if n in avg_metrics]
        dir_metric_list  = [n for n in dir_level_metric_names if n in avg_metrics]

        def _print_metric_group(title, names, avg_metrics, metric_direction):
            if not names:
                return
            print(f"{C_BOLD}{C_YELLOW}  {title}{C_RESET}")
            print(sep)
            for k in names:
                v   = avg_metrics[k]
                higher_is_better = metric_direction.get(k, True)
                arrow = '↑' if higher_is_better else '↓'
                arrow_color = C_GREEN if higher_is_better else C_RED
                val_str = f"{v:.4f}" if not np.isnan(v) else "N/A"
                name_col = f"{C_BOLD}{C_WHITE}{k:<12}{C_RESET}"
                arrow_col = f"{arrow_color}{arrow}{C_RESET}"
                val_col   = f"{C_CYAN}{val_str}{C_RESET}"
                print(f"  {name_col} {arrow_col}  {val_col}")
            print(sep)

        _print_metric_group("Full-Reference (FR) Metrics", fr_metric_list,   avg_metrics, METRIC_DIRECTION)
        _print_metric_group("No-Reference  (NR) Metrics", nr_metric_list,    avg_metrics, METRIC_DIRECTION)
        _print_metric_group("Directory-Level Metrics",     dir_metric_list,  avg_metrics, METRIC_DIRECTION)

        print(f"{C_BOLD}{C_CYAN}{'═'*42}{C_RESET}\n")

        # Also log to file (plain text, no ANSI) — suppress screen handlers to avoid duplicate output
        screen_handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
        for h in screen_handlers:
            logger.removeHandler(h)

        logger.info(f"{'='*42}")
        logger.info(f"  Average Metrics for [{dir_name}]")
        logger.info(f"{'='*42}")
        for group_title, names in [
            ("FR Metrics", fr_metric_list),
            ("NR Metrics", nr_metric_list),
            ("Directory-Level Metrics", dir_metric_list),
        ]:
            if names:
                logger.info(f"  --- {group_title} ---")
                for k in names:
                    v = avg_metrics[k]
                    arrow = '↑' if METRIC_DIRECTION.get(k, True) else '↓'
                    val_str = f"{v:.4f}" if not np.isnan(v) else "N/A"
                    logger.info(f"    {k:<12} {arrow}  {val_str}")
        logger.info(f"{'='*42}\n")

    logger.info("===== Evaluation Completed =====")


if __name__ == "__main__":
    main()
