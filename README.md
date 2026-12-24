# HiFiPix: Bringing High-Fidelity Real-World Super-Resolution Back to Pixel Space

<div>
    <a href='https://24wenjie-li.github.io/' target='_blank'>Wenjie Li<sup>1,2</sup></a>&emsp;
    <a href='https://github.com/ChrisDud0257' target='_blank'>Du Chen<sup>2</sup></a>&emsp;
    <a href='https://openreview.net/profile?id=~Hui_Wang8' target='_blank'>Hui Wang<sup>2</sup></a>&emsp;
    <a href='https://openreview.net/profile?id=~Linlong_Fan3' target='_blank'>Linlong Fan<sup>2</sup></a>&emsp;
    <a href='https://youweilyu.github.io/' target='_blank'>Youwei Lv<sup>2</sup></a>&emsp;
    <a href='https://openreview.net/profile?id=~Zeyi_Chen2' target='_blank'>Zeyi Chen<sup>2,3</sup></a>&emsp;
    <a href='https://openreview.net/profile?id=~Zehan_Chen3' target='_blank'>Zehan Chen<sup>2,3</sup></a>&emsp;
    <a href='https://scholar.google.com/citations?hl=zh-CN&user=Pcsml4oAAAAJ' target='_blank'>Jinwei Chen<sup>2</sup></a>&emsp;
    <a href='https://gh-home.github.io/' target='_blank'>Heng Guo<sup>1</sup></a>&emsp;
    <a href='https://zhanyuma.cn/' target='_blank'>Zhanyu Ma<sup>1</sup></a>&emsp;
    <a href='https://fqnchina.github.io/' target='_blank'>Qingnan Fan<sup>2</sup></a>&emsp;
</div>
<div>
    <sup>1</sup>Beijing University of Posts and Telecommunications, <sup>2</sup>vivo Mobile Communication Co. Ltd, <sup>3</sup>Zhejiang University
</div>

&nbsp;&nbsp;<br>
<a href='https://arxiv.org/abs/2610.35515'><img src='https://img.shields.io/badge/arXiv-2610.35515-b31b1b.svg'></a> &nbsp;&nbsp;

## 🔥 <a name="news"></a>News
- [ ] Relase our training code and implementation details.
- [x] Release the HiFiPix, including the inference codes, benchmark, and pretrained weight.
- [x] This repo is created and paper is relased.
      
:hugs: If HiFiPix is helpful to your projects, please help star this repo. Thanks! :hugs:

## ⚙️ Dependencies and Installation
```
# git clone this repository
git clone https://github.com/24wenjie-li/HiFiPix.git
cd HiFiPix

# create an environment 
conda create -n HiFiPix python=3.9
conda activate HiFiPix
pip install -r requirements.txt
```

## 🌈 <a name="start"></a>Quick Evaluation
#### Step 1: Download the test datasets
- **Download RealSR and DrealSR testsets** from [GoogleDrive](https://drive.google.com/drive/folders/1XJY9Qxhz0mqjTtgDXr07oFy9eJr8jphI?usp=drive_link) or [OneDrive](https://1drv.ms/f/c/d75249b59f444489/EsQQ2LLXp7pHsYMBVubgcsYBvEQXMmcNXGnz695odCGByQ?e=cRTmOX). We sincerely thank the authors of StableSR for their well-curated test dataset.
- **Download the GeneralMix subset of GGT-100K testsets** from [Huggingface](https://huggingface.co/datasets/VCLab-PolyU/GGT-100K/blob/main/GGT-100K/test.zip). We sincerely thank the authors of GGT-100K for their well-curated test dataset.
- **Download our benchmark Dual-Q-Bench** from [GoogleDrive](https://drive.google.com/file/d/1TgAQNuEXtOo7FhlZyvQiGhDs9mL6wwCd/view?usp=drive_link).
- **Unzip** them into `val/Test_sets/`, the data folder should be like this:
```
├── val
    ├── Test_sets
        ├── GGT-100K-GeneralMix
        │   ├── lq
        │   ├── gt
        ├── Dual-Q-Bench
        │   ├── lq
        │   ├── hq
        ├── DrealSRVal_crop128
        │   ├── test_LR
        │   ├── test_HR
        ├── RealSRVal_crop128
            ├── test_LR
            ├── test_HR
```
#### Step 2: Download the pretrained models
- Download our lora weights to `weight_pixel/HiFiPix` from [GoogleDrive](https://drive.google.com/file/d/1Omdb1nTHD3ch4fvxs4Q7CoYHKUKwnIqR/view?usp=drive_link).
- Download the DINOv3-ConvNeXt-Large to `dinov3_gan/dinov3_weights` from [GoogleDrive](https://drive.google.com/file/d/1-kSZ2BfBJfO4DvEftju__XGT6Rsj596m/view).
- Download the Hidream-O1-Image from [HuggingFace](https://huggingface.co/Comfy-Org/HiDream-O1-Image).



#### Step 3: Run testing command
Use **Dual-Q-Bench** test set as the test example.
```
export HF_ENDPOINT=https://hf-mirror.com
python infer/infer_omgsr_hidream_patch.py \
    --input_image /data/Val/Dual-Q-Bench/lq/ \
    --output_dir ./results/hidream_Dual-Q-Bench \
    --hidream_o1_src /data/HiDream-O1-Image-main \
    --hidream_o1_model_path HiDream-ai/HiDream-O1-Image \
    --lora_path ./weight_pixel/HiFiPix \
    --use_vlm_ref \
    --upscale 1 \
    --t_pixelt 0.5
```
#### Step 4: Run testing metrics command
```
CUDA_VISIBLE_DEVICES=0 python scripts/metrics.py \
    --inp_imgs /path/to/SR \
    --gt_imgs /path/to/GT \
    --log ./logs/metrics \
    --resize_to 1024
```
#### Note: Pixel version of Zimage
We find that boundary artifacts may be due to model architecture, as this issue does not occur with [L2P](https://github.com/NJU-PCALab/L2P) (Pixel version of [Zimage](https://github.com/Tongyi-MAI/Z-Image)). However, we have not fine-tuned this version extensively. You can download this preliminary version to `weight_pixel/L2P` from [GoogleDrive](https://drive.google.com/file/d/1edOhLc_6r2s55RI7mR7P1pykrJpn2toD/view?usp=sharing) to try the pixel-based Zimage.

```
python infer/infer_omgsr_z_pixel.py \
    --input_image /data/Val/Dual-Q-Bench/lq/ \
    --output_dir ./results/zimage_pixel_dual \
    --lora_path ./weight_pixel/L2P \
    --zimage_path Tongyi-MAI/Z-Image-Turbo \
    --device cuda \
    --upscale 1 \
    --align_method adain \
    --weight_dpe bf16
```


## <a name="results"></a>🔎 Results
We have relased the `visual results` of our method for RealSR, DrealSR, GGT-GeneralMix, and Dual-Q-Bench test sets in [GoogleDrive](https://drive.google.com/file/d/1VeEN4FLykdDX788kiw_k42vQb--UrQ_X/view?usp=drive_link).

<details>
    <summary> Quantitative comparison with the state-of-the-art methods across real-world benchmarks (click to expand). </summary>
    <p align="center">
    <img width="900" src="img/quanti.png">
    </p>
</details>

<details>
    <summary> Qualitative comparisons with the state-of-the-art methods across real-world benchmarks (click to expand). </summary>
    <p align="center">
    <img width="900" src="img/quali.png">
    </p>
</details>


## 🎫 <a name="license"></a>License
This project is released under the [Apache 2.0 license](LICENSE).

## <a name="citation"></a>🎓 Citation
If our work is useful for your research, please consider citing:
```
@inproceedings{li2026hifipix,
  title={HiFiPix: Bringing High-Fidelity Real-World Super-Resolution Back to Pixel Space},
  author={Li, Wenjie and Chen, Du and Wang, Hui and Fan, Linlong and Lv, Youwei and Chen, Zeyi and Chen, Zehan and Chen, Jinwei and Guo, Heng and Ma, Zhanyu and Qingnan Fan},
  booktitle={ICLR},
  year={2027}
}
```
