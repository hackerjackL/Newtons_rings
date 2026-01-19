# Newtons_rings

**Newtons_rings** is a high-fidelity, physics-based simulation engine and benchmark suite for optical Newton's rings analysis. It bridges the gap between physical optics and computer vision, enabling the development and evaluation of algorithms for precision optical metrology.

## Features

*   **Physics-Based Rendering (L0-L2 Model)**: Simulates the complete imaging pipeline from wave optics interference (L0) to optical aberrations (L1) and sensor noise/ISP (L2).
*   **Multi-Domain Support**: Generates data across diverse domains, including monochromatic industrial setups, broadband microscopic views, and high-precision scientific instruments.
*   **Benchmark Suite**: Includes comprehensive baselines ranging from classical template matching to modern Deep Learning (ResNet, ViT) and Machine Learning approaches.
*   **Highly Configurable**: Fully controlled via YAML configuration files to simulate various physical parameters (Curvature $R$, Wavelength $\lambda$, Noise levels).

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Newtons_rings.git
cd Newtons_rings

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate a Small Dataset

To verify the installation, generate a small dataset using the easy configuration:

```bash
python generate_dataset_torch.py --config configs/benchmark_easy.yaml --output_dir out/_debug_easy --num_train 10 --num_val 0 --num_test 0
```

### 3. Run a Baseline

Run a simple classical template matching baseline on the generated data:

```bash
python baselines/run_baseline.py \
    --method classical \
    --data_root out/_debug_easy \
    --output_dir results/test_run
```

## Documentation

Detailed documentation is available in the `docs/` directory:

*   [**Physical Theory**](docs/theory.md): Details of the L0-L2 simulation model and wave optics formulas.
*   [**Software Architecture**](docs/architecture.md): Overview of the codebase structure and modules.
*   [**Dataset Specification**](docs/dataset.md): Explanation of output formats, label fields, and configurations.
*   [**Benchmark Guide**](docs/benchmark.md): Instructions for running and extending the benchmark algorithms.

## Citation

If you use this code for your research, please cite:

```bibtex
@misc{newtonsrings2025,
  author = {Project Contributors},
  title = {Newtons_rings: A High-Fidelity Physics Simulation Engine},
  year = {2025},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/yourusername/Newtons_rings}}
}
```

## License

This project is licensed under the MIT License.
