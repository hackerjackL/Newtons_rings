# Benchmark Guide

This document explains how to run the benchmark suite to evaluate algorithms on the generated datasets.

## 1. Environment Setup

Ensure you have installed the dependencies:

```bash
pip install -r requirements.txt
```

## 2. Generating the Benchmark Dataset

Before running baselines, you need to generate the data. We recommend using the `benchmark_hard` config for standard evaluation.

```bash
# Generate the full benchmark dataset
python generate_dataset_torch.py --config configs/benchmark_hard.yaml --device cuda:0
```

This will create the dataset in `out/benchmark_hard/`.

## 3. Running Baselines

The project provides a unified entry point `baselines/run_baseline.py` for all methods.

### A. Classical Methods (Training-Free)

Run **Template Matching**, which generates physics-based templates to find the best $R$.

```bash
python baselines/run_baseline.py \
    --method classical \
    --data_root out/benchmark_hard \
    --output_dir results/classical_run
```

### B. Machine Learning Methods (Feature-Based)

Train a **Random Forest** or **XGBoost** regressor on handcrafted features (HOG, LBP, etc.).

```bash
python baselines/run_baseline.py \
    --method ml \
    --model_type xgboost \
    --data_root out/benchmark_hard \
    --output_dir results/ml_run
```

### C. Deep Learning Methods

Train a deep neural network (e.g., ResNet18, ViT).

```bash
python baselines/run_baseline.py \
    --method dl \
    --model_type resnet18 \
    --epochs 50 \
    --batch_size 32 \
    --data_root runs/benchmark_std \
    --output_dir results/dl_run
```

## 4. Evaluation Metrics

The benchmark evaluates performance using the following metrics:

*   **MAE (Mean Absolute Error)**: $\frac{1}{N} \sum |R_{pred} - R_{gt}|$
*   **MAPE (Mean Absolute Percentage Error)**: $\frac{1}{N} \sum |\frac{R_{pred} - R_{gt}}{R_{gt}}| \times 100\%$
*   **R² Score**: Coefficient of determination.

Results are saved as `metrics.json` in the output directory.

## 5. Directory Structure for Baselines

*   `baselines/methods/classical`: Implementation of Template Matching.
*   `baselines/methods/ml`: Feature extraction and Scikit-Learn wrappers.
*   `baselines/methods/dl`: PyTorch Lightning modules for Deep Learning.
