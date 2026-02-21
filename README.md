# Physics-Informed Computational Metrology for Newton's Rings

**A Benchmark and Observability Analysis**

## 📖 Introduction
This project introduces a **physics-informed computational imaging framework** and a rigorous **benchmarking protocol** for Newton's rings metrology. By bridging the gap between deterministic wave-optics laws and stochastic data-driven learning, we address critical challenges in micro-nanoscale metrology, including spectral decoherence, geometric non-axiality, and stochastic-hardware coupling.

Our approach integrates a differentiable wave-optics forward model with a sensor-aware degradation pipeline, enabling end-to-end gradient-based inference. Extensive evaluations demonstrate that embedding physical inductive biases significantly enhances the robustness of deep learning models, particularly in low-observability regimes.

## ✨ Key Features
- **Physics-Informed Simulation**: A PyTorch-accelerated differentiable engine that models wave interference, optical propagation, and sensor physics.
- **Multi-Level Benchmark**:
    - **Ideal Track**: Theoretical observability limits.
    - **Hybrid-20k Track**: Large-scale synthetic-real pairs with geometric and spectral perturbations.
- **Comprehensive Evaluation**: Standardized evaluation of Classical algorithms (FTP, Hough, Phase Unwrapping), Machine Learning (SVR, Ridge), and Deep Learning (ResNet, Swin, ViT, FNO) models.

## 🚀 Environment Setup

This project is optimized for high-performance computing environments.

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/luohaowen/Newtons_rings.git
    cd Newtons_rings
    ```
2.  **Install Dependencies**:
    ```bash
    conda create -n myenv python=3.10
    conda activate myenv
    pip install -r requirements.txt
    ```

## 🛠️ Core Workflow

The benchmark workflow consists of three main stages:

### 1. Data Generation
Generate the benchmark dataset using the PyTorch-accelerated physics engine.
```bash
# Generate the Hybrid-20k dataset (default config)
python generate_dataset_torch.py --config configs/benchmark.yaml --device cuda
```
*Note: This will generate the dataset in `out/benchmark_20k`.*

### 2. Benchmarking
Run the standardized evaluation matrix. This script automatically handles:
- **Deep Learning (DL)**: ViT, Swin Transformer, ResNet, FNO (Physics-Decoupled).
- **Machine Learning (ML)**: SVR, Ridge (with Combo features).
- **Classical Methods**: FTP, Hough Transform, Phase Unwrapping.

```bash
# Run the final matrix experiments (Sequential execution for safety)
python run_final_matrix.py
```
*Note: Results are saved to `runs/final_matrix_20k`.*

### 3. Evaluation and Summarization
Summarize the results into a comprehensive report (CSV/JSON).

```bash
# Summarize results from the run directory
python summarize_final_matrix.py --run_dir runs/final_matrix_20k
```


## 📄 License
This project is licensed under the MIT License.
