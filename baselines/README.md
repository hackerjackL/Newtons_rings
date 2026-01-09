# Newton's Rings Benchmark Baselines

This directory contains a structured collection of baseline algorithms for the Newton's Rings Spectral-Geometric Benchmark.

## Directory Structure

### `common/`
Shared utilities for all baselines.
- `dataset_utils.py`: Unified `NewtonRingsDataset` loader (supports RGB/RAW, Train/Val/Test splits).
- `metrics.py`: Standardized metrics (R2, MAPE, MAE).

### `rgb/`
Baselines operating on standard 8-bit sRGB images (Simulated Camera Output).
- **`classical/`**:
  - `radial_profile.py`: 1D Signal Processing (Peak Counting). Robust baseline.
  - `hough_transform.py`: 2D Geometric Detection. "Negative Control" (fails on complex data).
- **`ml/`**:
  - `random_forest.py`: Random Forest Regressor using HOG features. Demonstrates feasibility of texture-based physics extraction.
- **`dl/`**:
  - `resnet18.py`: Deep Learning Regression (End-to-End). State-of-the-art potential.

### `raw/`
Baselines for 16-bit linear RAW data (Future Work).
- Currently placeholders as the default benchmark config generates sRGB.

### `legacy/`
Archived scripts from previous development phases.

## Usage

All scripts are standalone and can be run directly. They default to looking for the dataset in `../../runs/vis512_final_benchmark`.

### 1. Run Classical Baselines
```bash
python rgb/classical/radial_profile.py
python rgb/classical/hough_transform.py
```

### 2. Run Machine Learning Baseline
```bash
python rgb/ml/random_forest.py
```

### 3. Run Deep Learning Baseline
```bash
python rgb/dl/resnet18.py --epochs 20
```

## Requirements
- `torch`, `torchvision`
- `numpy`, `scipy`, `scikit-learn`, `scikit-image`
- `opencv-python`
- `tqdm`
