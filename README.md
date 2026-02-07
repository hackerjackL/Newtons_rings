# Newtons_rings: Physics-Based Simulation and Benchmark for Optical Metrology

**Newtons_rings** is a physics-informed simulation engine and benchmarking suite designed for measuring the curvature radius of Newton's rings. This project provides a standardized framework to evaluate classical algorithms, Machine Learning (ML), and Deep Learning (DL) models under various experimental conditions.

---

## 🚀 Environment Setup

This project is optimized for high-performance computing environments (e.g., 64-core CPU + 48GB VRAM).

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/luohaowen/Newtons_rings.git
    cd Newtons_rings
    ```
2.  **Install Dependencies**:
    ```bash
    conda create -n luohaowen python=3.10
    conda activate luohaowen
    pip install -r requirements.txt
    ```

---

## 🛠️ Core Workflow

The benchmark workflow consists of four stages: data generation, classical verification, ML/DL matrix testing, and result summarization.

### 1. Data Generation
Generate synthetic datasets using a PyTorch-accelerated physics engine. Three difficulty levels are provided:

*   **Easy**: Ideal conditions (no offset, low noise).
*   **Medium**: Includes ±35px center offsets to test translation invariance.
*   **Hard**: Includes ±50px offsets, high noise (30e-), and 35% random occlusion.

```bash
# Generate Hard dataset using CUDA acceleration
python generate_dataset_torch.py --config configs/benchmark_hard.yaml --device cuda --micro_batch 64
```

### 2. Classical Methods
Evaluate traditional interferometry algorithms (e.g., FTP, Phase-shifting, Wavelet) under various perturbations.

```bash
# Run all classical experiments for the Medium level
python run_all_classical.py --level medium
```

### 3. Machine Learning (ML) Matrix
Perform a cross-evaluation of 8 feature extractors (HOG, LBP, FFT, Polar, etc.) and 5 regressors (XGB, SVR, RF, etc.).

```bash
# Run ML matrix in parallel (Optimized for 64 cores: 4 workers x 5 threads)
python run_all_ml_matrix.py --level hard
```

### 4. Deep Learning (DL) Training
Train 12 lightweight architectures (ResNet, EfficientNet, Swin, ViT, etc.) using **Multi-Task Learning (MTL)** and **Physics Feature Fusion**.

```bash
# Train DL models in parallel (Optimized for 48GB VRAM: 2 concurrent tasks)
python run_all_dl_matrix.py --level hard
```

---

## 📊 Evaluation and Summarization

After running experiments, generate a comprehensive summary table (MAPE, R2 Score, etc.):

```bash
# Summarize results for the Hard level
python summarize_results.py --level hard
```
Results are saved as `all_results_summary.csv` in the corresponding `runs/benchmark_[level]/` directory.

---

## 🔬 Experimental Insights

Based on benchmark results across three difficulty levels:
1.  **Sensitivity of Classical Methods**: Traditional algorithms are highly sensitive to center offsets, with error rates increasing significantly when the fringe center deviates from the image center.
2.  **Robustness of Convolutional Networks**: DL models exhibit strong translation invariance, maintaining high precision (MAPE < 2%) even with large center offsets.
3.  **Impact of Occlusion**: In "Hard" scenarios with 35% occlusion, DL models utilizing MTL (wavelength reconstruction) and physics priors demonstrate the ability to infer global curvature from partial fringe patterns.

---

## 📝 Citation and License

If you use this project in your research, please cite:
```bibtex
@article{newtonsrings2026,
  title={Bridging Physics and AI: A Robust Benchmark for Newton's Rings Metrology},
  author={Luo, Haowen},
  year={2026}
}
```
This project is licensed under the MIT License.
