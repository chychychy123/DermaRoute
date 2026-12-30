# DermaRoute: Spatial Routing Across Transformer Depths for Skin Lesion Segmentation

[Overview](#overview) · [Results](#results) · [Installation](#installation) · [Inference](#inference) · [Data preparation](#data-preparation) · [Training](#training) · [Evaluation](#evaluation) · [Reproducibility](#reproducibility)

DermaRoute uses local U-Net predictions to decide where to recover missed lesion regions and where to refine the contour. Two decoders share a frozen DINOv2 encoder. The routing rule has no trainable parameters.

## Release

- [Main paper](paper/main.pdf) · [Supplementary material](supplement/supplement.pdf) · [Framework PDF](assets/framework.pdf)
- Python code, exact split lists, archived per-image counts and statistical checks are included.
- The companion **DermaRoute_weights.zip** contains the frozen encoder, 18 task checkpoints and six joint-head controls. Extract it **inside this directory** to create `weights/`.

## Overview

<p align="center">
  <img src="assets/framework.png" alt="DermaRoute architecture. U-Net controls the spatial weights of the block 6 and block 12 decoders." width="100%">
</p>

A faint margin can require mask expansion while a nearby sharp edge requires retraction. Moving one threshold on a fixed score map can only expand or shrink the mask. DermaRoute can do both in one image.

1. **Depth-specific prediction.** The contour head reads block 6 and the region head reads block 12. Both predict the complete lesion mask. The filenames `h5.pt` and `h11.pt` use zero-based block indices.
2. **Spatial routing.** Let *m* be the 15 × 15 local mean of U-Net probabilities with reflected padding. Set *r* = 4*m*(1 − *m*). The weights for U-Net, region and contour are 1, 1.75 − 1.5*r* and 0.25 + 1.5*r*. Divide the weighted sum of clipped logits by three, apply sigmoid and threshold at 0.5.

See [models.py](models.py) for online inference and [data/fusion.py](data/fusion.py) for the ablation rules.

## Results

Matched runs, mean ± sample SD across seeds 42, 43 and 44. Scores are percentages. Global IoU and Dice pool pixels. Boundary IoU averages the overlap of seven-pixel inner bands per image.

| Dataset | Model | Global IoU | Dice | Boundary IoU |
|:--|:--|--:|--:|--:|
| ISIC 2017 | U-Net | 76.03 ± 0.42 | 86.39 ± 0.27 | 46.45 ± 0.42 |
| | **DermaRoute** | **81.84 ± 0.18** | **90.01 ± 0.11** | **50.80 ± 0.51** |
| ISIC 2018 | U-Net | 77.91 ± 0.49 | 87.58 ± 0.31 | 39.21 ± 0.75 |
| | **DermaRoute** | **82.43 ± 0.10** | **90.37 ± 0.06** | **42.38 ± 0.46** |
| PH² | U-Net | 80.49 ± 0.31 | 89.19 ± 0.19 | 32.10 ± 0.54 |
| | **DermaRoute** | **85.47 ± 0.10** | **92.17 ± 0.06** | **36.13 ± 0.36** |

<p align="center">
  <img src="assets/ablation.png" alt="Branch additions relative to U-Net across three datasets" width="540">
</p>

Each arrow adds the missing branch. The final block gives the larger global IoU increment and the intermediate block the larger Boundary IoU increment in all nine dataset–seed comparisons. The two transformer heads alone capture most of the overlap gain. With all three predictors fixed, spatial routing improves Boundary IoU over image-mean weights by 1.29 and 0.82 points on the two ISIC sets. The corresponding PH² interval includes zero.

[Per-seed scores](data/summary.csv) · [Paired intervals](data/paired.csv) · [Training curves](data/loss_curves.csv) · [Timing](data/inference.csv)

## Installation

Tested on CPU with Python 3.12 and PyTorch 2.6. For GPU training, install a CUDA-compatible [PyTorch build](https://pytorch.org/get-started/locally/) first. Run all commands from this repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell activate the environment with `.\.venv\Scripts\Activate.ps1`. The DINOv2 inference modules are included. No automatic weight downloads are required.

## Inference

Extract the weights archive here. Verify its contents with `python check_weights.py`.

```text
weights/
  dino.pt
  isic2017_42/
    unet.pt
    h5.pt
    h11.pt
    joint.pt
  isic2017_43/ ...
  isic2017_44/ ...
  isic2018_42/ ...
  isic2018_43/ ...
  isic2018_44/ ...
```

```bash
python predict.py --image path/to/image.jpg --source isic2017 --seed 42 --device cpu --out outputs/example
```

The input is resized to 256 × 256. The new output directory contains a binary `mask.png` and a float32 `probability.npy`. Choose a fresh output path for each call. For GPU inference use `--device cuda` on an allocated device.

## Data preparation

Obtain the [ISIC](https://www.isic-archive.com/) and [PH²](https://www.fc.up.pt/addi/ph2%20database.html) data under their respective access terms. The paper used the preprocessed layout of [UltraLBM-UNet](https://arxiv.org/abs/2512.21584v2). Raw challenge downloads may differ in names, resolution and encoding. The split CSVs give the expected filenames and SHA-256 hashes for both images and masks. Medical images are excluded from this distribution.

```text
datasets/
  ISIC/isic2017/{train,val}/{images,masks}/
  ISIC/isic2018/{train,val}/{images,masks}/
  PH2/val/{images,masks}/
```

| Manifest | Fitting | Internal validation | Held out |
|:--|--:|--:|--:|
| [ISIC 2017](splits/isic2017.csv) | 1,350 | 149 | 650 |
| [ISIC 2018](splits/isic2018.csv) | 1,698 | 188 | 808 |
| [PH²](splits/ph2.csv) | 0 | 0 | 200 |

The on-disk ISIC `val` folders contain the held-out images. The internal validation partition comes from the on-disk training pool. Use `--root` to point to the directory containing `ISIC` and `PH2`. Add `--check-files` to check the relevant split hashes.

## Training

Each branch trains independently. To test one optimization step and validation on two examples per split, add `--smoke`. This writes no checkpoints. Full runs use the following Bash loop.

```bash
set -e
for src in isic2017 isic2018; do
  for seed in 42 43 44; do
    for branch in unet h5 h11 joint; do
      python train.py --source "$src" --seed "$seed" --branch "$branch" --root datasets --device cuda --output runs
    done
  done
done
cp weights/dino.pt runs/dino.pt
```

The joint head is an optional control. The default predictor uses only U-Net, h5 and h11. Pass `--weights runs` to evaluate fresh fits. Use a new output root for repeated runs.

- 300 epochs, batch size 8, AdamW, initial LR 0.001, weight decay 0.01, cosine decay to 0.00001, gradient norm cap 5.
- Apply the same random D4 transform to image and mask before encoding. Both single-depth decoders zero the unused feature channels.
- Binary cross-entropy plus per-image soft Dice loss. Update EMA once per epoch with decay 0.9. Select the earliest minimum EMA validation loss among 60 checks, one every five epochs.

The portable trainer encodes transformed images on demand. The original experiment cached the eight transformed views and used a separate training RNG setup. This release preserves the architecture, loss and selection protocol. Fresh training can differ in minibatch order, runtime and numerical results.

## Evaluation

```bash
python predict.py --dataset isic2017 --source isic2017 --seed 42 --root datasets --joint --check-files --out outputs/isic2017_42
python predict.py --dataset ph2 --source isic2017 --seed 42 --root datasets --out outputs/ph2_from17_42
python predict.py --dataset ph2 --source isic2018 --seed 42 --root datasets --out outputs/ph2_from18_42
```

Read `metrics.json` in each output directory. Repeat for seeds 43 and 44 and the corresponding ISIC 2018 split. On PH² compute the arithmetic mean of the two source **scores** within each seed before summarizing across seeds. Models are never fit on PH².

| Key | Prediction |
|:--|:--|
| U / A / B / AB | U-Net / U + Region / U + Contour / DermaRoute |
| mid / deep / joint | Block 6 / block 12 / concatenated features |
| pair / equal / average | Two transformer logits / three logits / three probabilities |
| constant / reverse / shift | Image mean / reversed / shifted on both axes |

See [data/README.md](data/README.md) for the remaining keys. The external UltraLBM-UNet comparator is included as archived scores and counts only.

## Reproducibility

To reproduce the paper statistics without images or weights, install NumPy and run

```bash
python data/verify_counts.py
python build_tables.py
```

The first command checks 198 summaries and 189 paired intervals from 122,628 records using 10,000 paired image resamples. The second regenerates selected tables and checks branch rankings, localization and timing. These intervals condition on the fitted networks. Earlier test results informed decoder selection and the initial focus on seed 44. We report all three seeds.

Single-image inference uses online FP32. Split evaluation emulates the stored FP16 feature grids and transformer probabilities for fusion. CPU and GPU arithmetic can move pixels across the threshold. In a CPU spot check on the first held-out image of each ISIC split at seed 42, the masks differed from the archive at 0 and 4 of 65,536 pixels, respectively. Use the archived counts for exact numerical checks.

## Acknowledgments

We use [DINOv2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) ViT-S/14 with four registers. The included upstream files retain their [Apache 2.0 license](dinov2/LICENSE). Published comparison values are credited to [Fan et al., Table 1](https://arxiv.org/abs/2512.21584v2). The README layout was inspired by [ExCEL](https://github.com/zwyang6/ExCEL).

## Citation

The manuscript is anonymous. Use the following title-only entry until author and publication details are available.

```bibtex
@misc{dermaroute,
  title = {{DermaRoute}: Spatial Routing Across Transformer Depths for Skin Lesion Segmentation},
  note = {Research manuscript}
}
```

For research use. Clinical performance has not been established.
