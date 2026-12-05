# Histopathology Image Generation with DDPM

**ECE 285 Homework 3 — Yang Zeng**

A PyTorch implementation of an unconditional denoising diffusion probabilistic model (DDPM) for generating **64 × 64 histopathology images**. The diffusion process and time-conditioned U-Net are implemented directly, without a diffusion-model library or pretrained denoiser.

## Results

The model was trained on 5,179 images for 400 epochs. Each checkpoint below was evaluated on 352 generated images and 352 training-reference images.

| Epoch | FID ↓ | Inception Score ↑ | Real / generated |
|---|---:|---:|---:|
| 200 | 98.1659 | 3.7413 | 352 / 352 |
| 400 | **78.4660** | **3.7498** | 352 / 352 |

These are the observed results, not guaranteed results for every rerun. Full values and evaluation metadata are in [metrics_200.json](results/metrics_200.json) and [metrics_400.json](results/metrics_400.json). Only machine-specific absolute directory prefixes have been removed from those records.

### Training loss

![Full 400-epoch training loss](results/loss_curve.png)

The curve shows unsmoothed, sample-weighted epoch noise-prediction MSE. The final value is **0.026796**, with 64,778 successful optimizer updates recorded in [loss.csv](results/loss.csv).

### Selected generated samples

| Epoch 200 | Epoch 400 |
|:---:|:---:|
| ![Selected epoch 200 samples](results/selected_200.png) | ![Selected epoch 400 samples](results/selected_400.png) |

These are **manually selected examples**, not random batches or estimates of average quality. Each grid contains 16 different images, with nonoverlapping file indices between checkpoints. Original pixels have not been altered; only grid assembly was performed. Selection favors natural color, visible structure, and varied tissue-like texture. The full output pools also include over-dark, saturated, and almost blank samples. Numerical evaluation uses all 352 generated images per checkpoint, independently of this selection.

The sample indices, source paths, and image hashes are documented in [selection_manifest.json](results/selection_manifest.json). The full generated pools and individual selected PNGs are not bundled with this lightweight repository.

## Files

| File | Purpose |
|---|---|
| `model.py` | Time embedding, residual U-Net, and bottleneck attention |
| `diffusion.py` | Forward noising and ancestral DDPM sampling |
| `common.py` | Recursive image dataset, seeding, device choice, checkpoint loading |
| `train.py` | Training, EMA, checkpoint resume, previews, and loss recording |
| `sample.py` | Generate individual PNG images from EMA weights |
| `evaluate.py` | PyTorch-Ignite FID and Inception Score |
| `requirements.txt` | Runtime dependencies |
| `results/` | Recorded losses, metrics, and qualitative grids |

## Installation

Use Python 3.10+ and a compatible PyTorch/torchvision installation. A CUDA GPU is recommended for training and sampling.

```bash
python -m pip install -r requirements.txt
```

The recorded evaluation used PyTorch **2.7.1+cu128**. Other dependencies are specified by compatible ranges rather than an exact environment lock, so cross-version bitwise reproducibility is not claimed.

## Dataset

Download the assigned [Scientific Image Classification Dataset on Kaggle](https://www.kaggle.com/datasets/rushilprajapati/data-final). Use **only the Histopathology collection**, containing 5,179 images. Other scientific-image categories in the archive are not part of this experiment.

Place the collection under `data/Histopathology/`, optionally with nested image subdirectories. The loader reads image files recursively and does not require class labels. The dataset is not redistributed in this repository.

Preprocessing converts images to RGB, resizes the shorter edge to 64 with bilinear interpolation, center-crops to 64 × 64, applies random horizontal/vertical flips during training, and maps pixels to [-1, 1]. Evaluation omits the flips. No held-out split or stain normalization is used.

## Training

Run commands from the repository root. To reproduce the documented two-stage training schedule, first train to epoch 200:

```bash
python train.py \
  --data data/Histopathology \
  --out outputs/ddpm64 \
  --size 64 --base 64 --steps 1000 \
  --epochs 200 --batch-size 32 --lr 0.0002 \
  --dropout 0.1 --ema-decay 0.999 --seed 42 \
  --preview-every 10 --workers 4 --device cuda
```

Save a separate copy of the epoch-200 checkpoint before continuing, because `latest.pt` is replaced after each completed epoch:

```bash
cp outputs/ddpm64/latest.pt outputs/ddpm64/epoch_200.pt
```

Resume to epoch 400 using the same dataset and training settings:

```bash
python train.py \
  --data data/Histopathology \
  --out outputs/ddpm64 \
  --size 64 --base 64 --steps 1000 \
  --epochs 400 --batch-size 32 --lr 0.0002 \
  --dropout 0.1 --ema-decay 0.999 --seed 42 \
  --preview-every 10 --workers 4 --device cuda \
  --resume outputs/ddpm64/latest.pt

cp outputs/ddpm64/latest.pt outputs/ddpm64/epoch_400.pt
```

`--epochs` specifies the total endpoint, not additional epochs. Resume validates the original size, width, diffusion steps, dropout, batch size, learning rate, EMA decay, seed, workers, and resolved image paths. If reducing batch size to fit a different GPU, choose it before starting the run and retain it when resuming.

| Hyperparameter | Documented setting |
|---|---|
| Resolution / base channels | 64 × 64 / 64 |
| U-Net parameters | 16,817,347 |
| Channel multipliers | 1, 2, 4, 4 |
| Diffusion schedule | 1,000 steps, linear beta from 0.0001 to 0.02 |
| Objective | Mean squared noise-prediction error |
| Optimizer | AdamW, betas (0.9, 0.999), weight decay 0 |
| Learning rate / batch size | 0.0002 / 32 |
| Epochs / training seed | 400 / 42 |
| Dropout / gradient clipping | 0.1 / norm 1.0 |
| EMA | Maximum decay 0.999, early-update warmup |
| Precision | CUDA FP16 automatic mixed precision |

Training writes `config.json`, `image_manifest.txt`, `loss.csv`, `loss_curve.png`, `real_images.png`, and `latest.pt` under the output directory. Every 10 epochs, the example commands generate a 16-image preview using fixed initial noise and sampling seed 123. Preview generation happens before that epoch's checkpoint save and is additional to the logged training-loop time. Set `--preview-every 0` to disable previews.

## Generate evaluation images

Use individual PNG files for FID/IS, never a collage. This example generates 352 images per checkpoint, with sampling seed 2026 and batch size 32:

```bash
python sample.py \
  --checkpoint outputs/ddpm64/epoch_200.pt \
  --out outputs/eval_200_generated5179 \
  --n 352 --batch-size 32 --seed 2026 --device cuda

python sample.py \
  --checkpoint outputs/ddpm64/epoch_400.pt \
  --out outputs/eval_400_generated5179 \
  --n 352 --batch-size 32 --seed 2026 --device cuda
```

The directory suffix `5179` is retained from the original experiment naming; **the commands generate 352 images**, as set by `--n`. The repository includes generation metadata for epoch 200, which confirms seed 2026 and batch size 32. Equivalent metadata was not available for the epoch-400 pool; its evaluation settings and observed metrics are recorded, but its generation seed cannot be independently verified from a saved manifest.

Each output directory must be empty before a new sampling run. Sampling performs all 1,000 ancestral DDPM steps and can take substantially longer than one training epoch. The image grid is saved outside the individual-image directory to keep it out of evaluation.

## Evaluate

The first evaluation downloads torchvision's pretrained Inception-v3 weights, so internet access is required unless the weights are already cached.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python evaluate.py \
  --real data/Histopathology \
  --fake outputs/eval_200_generated5179 \
  --out outputs/metrics_200.json \
  --size 64 --n 352 --batch-size 32 --workers 4 \
  --seed 42 --device cuda

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python evaluate.py \
  --real data/Histopathology \
  --fake outputs/eval_400_generated5179 \
  --out outputs/metrics_400.json \
  --size 64 --n 352 --batch-size 32 --workers 4 \
  --seed 42 --device cuda
```

The thread limits are optional and may help on shared machines with limited CPU allocation. After the progress bar reaches 100%, the CPU still computes the FID matrix square root. Evaluation finishes when the JSON results are printed and written, not when feature extraction ends.

**Evaluation protocol:**

- FID uses **torchvision ImageNet Inception-v3 average-pool 2,048-D features**, accumulated by PyTorch-Ignite. This is not the TensorFlow/pytorch-fid weight implementation and its values are not interchangeable with every FID implementation.
- IS uses the same network's 1,000-class probabilities and **one global estimate, without splits**.
- Both image sets undergo resize/center-crop to 64, bilinear resize to 299, and ImageNet mean/std normalization.
- Each checkpoint uses 352 generated images and 352 randomly selected training-reference images, with evaluation seed 42. The number actually used is recorded in JSON.
- This small-sample FID is sensitive to sample count: covariance rank is at most 351 for 2,048-D features. Scores do not establish statistical significance, clinical correctness, held-out generalization, or absence of memorization.

## Included and excluded artifacts

This repository includes executable source, dependencies, commands, the actual 400-epoch loss log, two evaluation records, and a few result grids. It excludes the dataset, virtual environments, model weights, and full generated-image pools. To regenerate images, train the model or supply your own trusted checkpoint. Checkpoint loading uses pickle; only load checkpoints from trusted sources.

## Background

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), Ho, Jain, and Abbeel.
- [PyTorch-Ignite FID/IS tutorial](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/).
