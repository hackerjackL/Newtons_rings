# Newton's Rings Simulation Data Generator

A reproducible, configurable, and labeled data generator for Newton's Rings experiments, designed for top-tier publication-grade research. This project generates PNG images with JSONL labels containing complete physical/imaging/noise parameters, with optional output of thickness/phase ground truth maps.

---

## Features

- **Reproducible**: Configuration + global seed + per-sample seed recorded in JSONL
- **Configurable**: All parameters in YAML with clear physical/imaging meaning and ranges
- **Three-layer complexity**: L0 (ideal interference) → L1 (imaging PSF/illumination) → L2 (Poisson-Gaussian noise/quantization/saturation/occlusion), enabling ablation studies
- **Dual-track output** (v3.0+): Paired RAW and sRGB tracks with the same physical ground truth
- **Physics-consistent**: Automatic verification scripts for \(r_m^2\)–\(m\) linearity and \(R\) regression
- **Extensible**: Modular architecture supporting custom light sources, camera models, and constraints

---

## Installation

We recommend using a virtual environment (Conda/venv):

```bash
pip install -r requirements.txt
```

### Requirements

- numpy
- Pillow
- PyYAML
- scipy
- tqdm
- alibabacloud-oss-v2 (optional, for cloud storage)

---

## Quick Start

### Basic Dataset Generation

Generate a dataset with default configuration:

```bash
python generate_dataset.py --config configs/newton_rings_default.yaml
```

Output will be in `out/newton_rings_sim/`:
- `images/{train,val,test}/*.png`
- `labels/{train,val,test}.jsonl` (one sample per line with parameters and GT)
- `dataset_config_resolved.yaml` (final resolved configuration for reproducibility)
- (Optional) `maps/{split}/*_t.npy`, `*_phi.npy`, `*_ideal.npy`

### RGB Camera Version (v1.1/v1.2 - Recommended for Top-tier Benchmarks)

The project supports both **grayscale intensity observation** and **RGB camera observation** tracks:

- **Grayscale Track**: Direct single-channel intensity output (more "physically pure")
- **RGB Track**: Spectral integration multiplied by camera **RGB spectral response** (true camera observation, not grayscale copied to 3 channels), then processed through WB/noise pipeline to output RGB PNG

Available configurations:
- `configs/vis512_rgb_monochrome_v11.yaml`: Monochromatic (e.g., 589.3nm) RGB camera observation
- `configs/vis512_rgb_narrowband_v11.yaml`: Narrowband random λ RGB camera observation
- `configs/vis512_rgb_white_v11.yaml`: White light (Gaussian spectrum integration) RGB camera observation
- `configs/vis512_rgb_ood_camlight_v12.yaml`: v1.2 strong OOD (val/test with both **OOD-Light** and **OOD-Cam**)

### v3.0 Benchmark Dataset (Recommended for Publications)

For publication-grade benchmarks with paired RAW/sRGB tracks and taxonomy-based OOD splits:

```bash
# Recommended: taxonomy-tree splits (pure OOD splits)
python generate_dataset.py --config configs/vis512_v3_taxonomy_tree_benchmark.yaml

# Or run the full release pipeline (dataset + cross-track views + checksums + physics report)
python tools/release_benchmark.py --config configs/vis512_v3_taxonomy_tree_benchmark.yaml --workers 4
```

---

## Physics Consistency Verification

Parse and verify the generated labels for analytical consistency checks (not dependent on image measurements):

```bash
python verify_physics.py --labels out/newton_rings_sim/labels/train.jsonl
```

Output includes:
- \(r_m^2\)–\(m\) linear fit \(R^2\)
- Relative error statistics for curvature radius \(R\) inferred from slope

---

## Project Structure

```
newton_rings/
├── src/newton_rings/          # Main source code
│   ├── core/                  # Core simulator modules
│   ├── rendering/             # Rendering pipeline
│   ├── camera/                # Camera subsystem
│   └── optics/                # Optics subsystem
├── configs/                   # Configuration files
├── baselines/                 # Baseline methods
├── benchmark/                 # Evaluation framework
├── tools/                     # Utility scripts
└── out/                       # Generated datasets
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed architecture documentation.

---

## Design Principles (Top-tier Publication Standards)

- **Interpretable parameters**: Every parameter in YAML has clear physical/imaging meaning and range
- **Three-layer complexity**: L0 (ideal interference) → L1 (imaging PSF/illumination) → L2 (Poisson-Gaussian noise/quantization/saturation/occlusion), enabling ablation studies
- **Reproducible**: Configuration + global seed + per-sample seed recorded in JSONL
- **Extensible**: Can add wave-optical PSF, multi-spectral/finite coherence models, or real camera noise statistics

---

## Benchmark Evaluation

For benchmark evaluation and protocol details, see [BENCHMARK.md](benchmark/BENCHMARK.md).

Quick evaluation example:

```bash
# 1) Generate dataset
python generate_dataset.py --config configs/vis512_v3_taxonomy_tree_benchmark.yaml

# 2) Run baseline
python baselines/run_baseline.py --method radial_fit --dataset_dir out/vis512_v3_taxonomy --output_dir preds_srgb --track srgb

# 3) Evaluate metrics
python benchmark/evaluate.py --dataset_dir out/vis512_v3_taxonomy --pred_dir preds_srgb --output results/eval_srgb.json
```

---

## Citation

If you use this project in your research, please cite:

```bibtex
@software{newton_rings_simulator,
  title = {Newton's Rings Simulation Data Generator},
  author = {School of Science, Cao, TianJin University of Commerce, AIboat project},
  year = {2025},
  url = {https://github.com/your-repo/newton_rings}
}
```

---

## License

See [LICENSE](LICENSE) file for details.

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) - Architecture and design documentation
- [BENCHMARK.md](benchmark/BENCHMARK.md) - Benchmark protocol and evaluation framework
- [CHANGELOG.md](CHANGELOG.md) - Version history and changes

---

**School of Science, Cao, TianJin University of Commerce, AIboat project**
