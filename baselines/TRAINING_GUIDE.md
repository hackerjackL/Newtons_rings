# Training Data Loading Guide

## Overview

The training script supports two data loading modes:

1. **Single-domain training** (legacy): Load a single labels file
2. **Multi-domain training** (v4.0 feature): Load data from multiple domains simultaneously

## Track (Image Track)

Training uses a **single track** (e.g., `srgb` or `raw`), specified via the `--track` parameter. All domains' images from the same track are loaded together.

Examples:
- `--track srgb`: Load srgb images from all domains
- `--track raw`: Load raw images from all domains

## Usage

### Mode 1: Single-Domain Training (Legacy)

```bash
# Use default train.jsonl and val.jsonl (if they exist)
python baselines/train_dl_baseline.py \
    --model_name resnet18 \
    --dataset_dir out/vis512_v4_publication_mini \
    --track srgb \
    --output_dir runs/dl_models/resnet18

# Or specify specific labels files
python baselines/train_dl_baseline.py \
    --model_name resnet18 \
    --dataset_dir out/vis512_v4_publication_mini \
    --train_labels labels/iid_train.jsonl \
    --val_labels labels/iid_val.jsonl \
    --track srgb \
    --output_dir runs/dl_models/resnet18
```

### Mode 2: Multi-Domain Training (v4.0 Recommended)

**Load and train on multiple domains simultaneously**:

```bash
# Load train data from all 6 domains
python baselines/train_dl_baseline.py \
    --model_name resnet18 \
    --dataset_dir out/vis512_v4_publication_mini \
    --domains iid wavelength_shift bandwidth_extreme spectral_shape difficulty system_variation \
    --track srgb \
    --output_dir runs/dl_models/resnet18_multi_domain

# Load only selected domains
python baselines/train_dl_baseline.py \
    --model_name resnet18 \
    --dataset_dir out/vis512_v4_publication_mini \
    --domains iid wavelength_shift \
    --track srgb \
    --output_dir runs/dl_models/resnet18_two_domains
```

## Data Loading Logic

### v4.0 Domain Structure

The dataset is organized by domains, with independent train/val/test splits for each domain:

```
labels/
├── iid_train.jsonl
├── iid_val.jsonl
├── iid_test.jsonl
├── wavelength_shift_train.jsonl
├── wavelength_shift_val.jsonl
├── wavelength_shift_test.jsonl
└── ... (other domains)
```

### Multi-Domain Loading

When using the `--domains` parameter:
- **Train data**: Automatically loads `{domain}_train.jsonl` files (for all specified domains)
- **Val data**: Automatically loads `{domain}_val.jsonl` files (for all specified domains)
- **Track**: All domains use the same track (e.g., srgb)

Example:
```bash
--domains iid wavelength_shift --track srgb
```

This loads:
- `iid_train.jsonl` + `wavelength_shift_train.jsonl` → merged into train dataset
- `iid_val.jsonl` + `wavelength_shift_val.jsonl` → merged into val dataset
- All images are loaded from `images_srgb/` directory (because `--track srgb`)

## Experimental Scenarios

### 1. IID Training (Single Domain)

```bash
python baselines/train_dl_baseline.py \
    --model_name resnet18 \
    --dataset_dir out/vis512_v4_publication_mini \
    --domains iid \
    --track srgb \
    --output_dir runs/dl_models/resnet18_iid
```

### 2. Domain Generalization (Multi-Domain Training)

```bash
# Train on multiple domains to improve generalization
python baselines/train_dl_baseline.py \
    --model_name resnet18 \
    --dataset_dir out/vis512_v4_publication_mini \
    --domains iid wavelength_shift bandwidth_extreme \
    --track srgb \
    --output_dir runs/dl_models/resnet18_dg
```

### 3. Cross-Domain Evaluation

```bash
# Train on domain A
python baselines/train_dl_baseline.py \
    --model_name resnet18 \
    --dataset_dir out/vis512_v4_publication_mini \
    --domains iid \
    --track srgb \
    --output_dir runs/dl_models/resnet18_train_iid

# Test on domain B (using run_probes.py and evaluate.py)
python tools/run_probes.py \
    --dataset_dir out/vis512_v4_publication_mini \
    --methods resnet18 \
    --track srgb \
    --labels_dir out/vis512_v4_publication_mini/labels \
    --out_dir runs/predictions
```

## Important Notes

1. **Track Consistency**: Training and testing must use the same track
2. **Domain Naming**: Domain names must match label filenames (e.g., `iid_train.jsonl` corresponds to domain `iid`)
3. **Data Volume**: Multi-domain training merges data from all domains; total samples = sum of samples from each domain
4. **Backward Compatibility**: Without the `--domains` parameter, behavior is identical to the legacy mode

## Example: Training on All 6 Domains

```bash
python baselines/train_dl_baseline.py \
    --model_name resnet18 \
    --dataset_dir out/vis512_v4_publication_mini \
    --domains iid wavelength_shift bandwidth_extreme spectral_shape difficulty system_variation \
    --track srgb \
    --batch_size 32 \
    --num_epochs 100 \
    --output_dir runs/dl_models/resnet18_all_domains
```

This loads:
- **Train**: Merged train data from 6 domains (80×6=480 samples)
- **Val**: Merged val data from 6 domains (10×6=60 samples)
- **Track**: All images loaded from `images_srgb/`

