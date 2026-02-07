# Technical Architecture

The **Newtons_rings** framework is designed as a modular, extensible suite for physics-based simulation and algorithm benchmarking. The architecture decouples the physical simulation from the algorithm evaluation framework.

---

## 1. Simulation Engine (`src/newton_rings_torch`)

The simulation engine is built on **PyTorch**, enabling high-performance, batched generation of synthetic data with GPU acceleration.

### 1.1 Computational Core (`core/`)
*   **`simulator_torch.py`**: The primary orchestrator. It manages the forward imaging pipeline by invoking specialized modules for interference, propagation, and acquisition.
*   **`spectral_torch.py`**: Implements numerical integration over polychromatic spectra.
*   **`psf_torch.py`**: Provides optimized convolution kernels for PSF modulation.
*   **`noise_model_torch.py`**: Implements Poisson-Gaussian noise statistics and ADC quantization.

### 1.2 Rendering Pipeline (`rendering/`)
*   **`params_builder.py`**: A YAML-driven parameter sampler that defines the domain-randomization strategy.
*   **`sequence_torch.py`**: (Optional) Framework for generating temporal sequences.

---

## 2. Benchmark Framework (`baselines/`)

The baseline framework provides a unified interface for evaluating disparate algorithm classes.

### 2.1 Unified Data Interface (`common/`)
*   **`NewtonRingsDataset`**: A robust data loader that parses standardized `.jsonl` labels. It supports on-the-fly image preprocessing, physics vector generation, and target normalization.
*   **`dl_utils.py` & `ml_utils.py`**: Contain the core methodologies, including **Physics Feature Fusion** (DL) and **Separate Scalers** (ML).

### 2.2 Algorithm Implementations (`methods/`)
*   **Classical**: Training-free algorithms implementing physical priors.
*   **Machine Learning**: Scikit-learn and XGBoost wrappers for feature-based regression.
*   **Deep Learning**: Torch-based training suite supporting over 12 SOTA backbones (ResNet, EfficientNet, ConvNeXt, Swin Transformer, ViT).

---

## 3. Evaluation & Logging

The project uses a structured logging and evaluation system:
*   **Metrics Engine**: Calculates MAE, MAPE, and R² scores across diverse domains.
*   **Visualization Suite**: Generates academic-grade scatter plots and residual analysis for model performance verification.
*   **Configuration Management**: All experiments are defined by YAML, ensuring reproducibility across different difficulty levels (Easy, Medium, Hard).
