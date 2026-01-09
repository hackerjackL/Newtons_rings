# Newton's Rings Benchmark & Data Generator

This repository provides a comprehensive simulation engine and benchmark framework for Newton's Rings experiments. It is designed to support research in optical measurement, image analysis, and physical parameter estimation by generating high-fidelity synthetic datasets with precise physical ground truths.

---

## Features

- **Physically Grounded Simulation**: Core engine based on wave interference principles, supporting configurable wavelengths, curvature radii, and refractive indices.
- **Three-Layer Complexity Model**:
  - **L0 (Ideal)**: Pure interference patterns without external factors.
  - **L1 (Optics)**: Incorporates optical system effects including Point Spread Function (PSF) blur and non-uniform illumination.
  - **L2 (Sensor)**: Full imaging pipeline simulation with Poisson-Gaussian noise, quantization, saturation, and environmental occlusions.
- **Multi-Track Output**: Simultaneous generation of 16-bit linear RAW images and 8-bit processed sRGB images.
- **High Performance**: PyTorch-accelerated backend supporting GPU generation and batch processing.
- **Domain Diversification**: Built-in support for generating Out-of-Distribution (OOD) datasets, including wavelength shifts, bandwidth variations, and system-specific noise profiles.

---

## Installation

### Prerequisites
- Python 3.10 or higher
- CUDA-compatible GPU (recommended for large-scale generation)

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd Newtons_rings

# Install dependencies
pip install -r requirements.txt
```

---

## Project Structure

```text
.
├── src/newton_rings_torch/    # Core simulation engine (PyTorch Backend)
│   ├── core/                  # Core physics & simulation modules
│   │   ├── simulator_torch.py # Main simulator class
│   │   ├── spectral_torch.py  # Spectral & color processing
│   │   ├── psf_torch.py       # Point Spread Function implementation
│   │   └── imaging_utils_torch.py # Illumination & vignetting utilities
│   ├── rendering/             # Rendering pipeline
│   │   ├── params_builder.py  # Parameter generation & sampling
│   │   ├── constraints.py     # Physical constraint enforcement
│   │   ├── single_sample_torch.py # Single image rendering logic
│   │   └── sequence_torch.py  # Batch/Sequence rendering logic
│   ├── camera_profiles.py     # Camera spectral response curves
│   ├── bayer_torch.py         # Bayer CFA & demosaicing models
│   ├── isp_torch.py           # Image Signal Processor (ISP) simulation
│   ├── noise_model_torch.py   # Poisson-Gaussian & sensor noise models
│   ├── config_utils.py        # YAML configuration parsers
│   └── dataset_generator_torch.py # Dataset split & manifest logic
├── configs/                   # Dataset & experiment configurations (YAML)
├── baselines/                 # Benchmark baseline algorithms
│   ├── common/                # Shared utilities (metrics, loaders, etc.)
│   └── rgb/                   # Baselines for sRGB track
│       ├── classical/         # Signal processing & geometric methods
│       ├── ml/                # Feature-based Machine Learning models
│       └── dl/                # End-to-end Deep Learning models
├── tools/                     # Utility scripts for analysis & maintenance
├── generate_dataset_torch.py  # Main entry point for data generation
└── verify_generated_dataset.py # Script for dataset integrity verification
```

For a detailed technical deep dive into the simulation principles and software design, please refer to [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Usage Guide

### 1. Generating a Dataset
The `generate_dataset_torch.py` script is the primary tool for creating synthetic data. It uses YAML configurations to define data distributions and split ratios.

```bash
# Generate a small verification dataset
python generate_dataset_torch.py --config configs/vis512_v4_publication_grade_mini.yaml --device cuda

# Generate the full benchmark dataset
python generate_dataset_torch.py --config configs/vis512_v4_publication_grade.yaml --device cuda
```

**Output Organization**:
By default, the output is saved in the `out/` directory with the following structure:
- `images_raw/`: 16-bit linear RAW PNGs.
- `images_srgb/`: 8-bit processed sRGB PNGs.
- `labels/`: Per-split JSONL files containing physical parameters and metadata.
- `manifest.json`: Summary of dataset splits, tracks, and versioning.
- `dataset_config_resolved.yaml`: The exact configuration used for reproducibility.

### 2. Understanding Labels
Each line in the `.jsonl` files represents one sample:
```json
{
  "image": "images_srgb/iid/train/sample_0.png",
  "sim_params": {
    "wavelength_m": 5.5e-07,
    "curvature_radius_m": 10.5,
    "refractive_index": 1.0,
    "center_dx_px": 5.2,
    "center_dy_px": -3.1
  },
  "metrics": { "visibility": 0.85 },
  "seed": 42
}
```

### 3. Verification
After generation, verify the dataset's integrity (checking for missing images or parameter mismatches):
```bash
python verify_generated_dataset.py --dataset_dir out/vis512_v4_publication
```

---

## Running Baselines

The framework includes several pre-implemented baselines for performance comparison.

### Classical Methods
Methods based on radial profile analysis or geometric transforms:
```bash
python baselines/rgb/classical/radial_profile.py
```

### Machine Learning
Models using HOG/LBP features with regressors (e.g., Random Forest, XGBoost):
```bash
python baselines/rgb/ml/random_forest.py
```

### Deep Learning
State-of-the-art end-to-end regression models (ResNet, Swin Transformer, etc.):
```bash
python baselines/rgb/dl/resnet18.py --epochs 20
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): Detailed explanation of physics principles, simulation layers (L0-L2), and PyTorch implementation.

---

## License

This project is licensed under the terms specified in the [LICENSE](LICENSE) file.

---
**School of Science, Tianjin University of Commerce**
