# NewtonRingsBench v1.0 — Benchmark Protocol

This protocol defines a **benchmark for parameter inversion and robustness evaluation** based on simulated Newton's Rings data, emphasizing:

- **Physics-interpretable ground truth** (curvature radius, center position, light source bandwidth/wavelength, imaging degradation parameters)
- **Systematic OOD (domain shift)** for measuring robust generalization
- **Reproducibility**: fixed configuration + fixed seed + fixed split lists (recorded in `labels/*.jsonl`)

---

## 1. Dataset Organization

Each dataset directory (`DATASET_DIR`) must contain:

```
DATASET_DIR/
├── images/
│   ├── train/*.png
│   ├── val/*.png
│   └── test/*.png
├── labels/
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
├── dataset_config_resolved.yaml
└── manifest.json
```

### Label Schema (`labels/*.jsonl`)

Each line corresponds to one sample and must include:

| Field | Type | Description |
|-------|------|-------------|
| `split` | string | `train` \| `val` \| `test` |
| `index` | int | Index within split (0-based) |
| `image` | string | Relative path (e.g., `images/train/000123.png`) |
| `seed` | int | Per-sample random seed for reproducibility |
| `sim_params` | dict | Ground truth and generation parameters |

**Required fields in `sim_params`:**
- `curvature_radius_m`: Curvature radius R (meters)
- `center_dx_px`, `center_dy_px`: Center offset from image center (pixels)
- `image_width`, `image_height`: Image dimensions (pixels)
- `pixel_size_m`: Physical pixel size (meters/pixel)
- `wavelength_m`: Reference wavelength (meters)
- `light_mode`: `monochrome` | `narrowband` | `white`

**Center coordinate definition:**
```
x₀ = (W - 1) / 2 + center_dx_px
y₀ = (H - 1) / 2 + center_dy_px
```

---

## 2. Benchmark Tasks

### Task T1: Curvature Radius Regression

| | |
|---|---|
| **Input** | Single-frame grayscale Newton's rings image `I` (512×512) |
| **Output** | Predicted curvature radius R̂ (meters) |
| **Ground Truth** | `sim_params.curvature_radius_m` |

### Task T2: Center Localization

| | |
|---|---|
| **Input** | Image `I` |
| **Output** | Predicted center coordinates (x̂₀, ŷ₀) (pixels) |
| **Ground Truth** | Derived from `center_dx_px`, `center_dy_px` and image dimensions |

### Optional Extensions (v1.1+)

- **T3**: Fringe counting / ring radii sequence
- **T4**: Phase / thickness map inversion (requires `save_gt_maps: true`)

---

## 3. Domains and Robustness Evaluation

This benchmark organizes testing along **Light Source Domain × Degradation Domain**:

### Light Source Domains

| Domain | Description |
|--------|-------------|
| `monochrome` | Fixed single wavelength |
| `narrowband` | Randomly sampled wavelength per image |
| `white` | Broadband white light (spectral integration with equivalent filter bandwidth) |

### Degradation Domains

| Domain | Description |
|--------|-------------|
| IID | In-distribution (same as training, `split_policy: iid`) |
| OOD | Out-of-distribution (defined by `ood_overrides`) |

### Reporting Requirements

Evaluations **must** separately report:
1. **IID-test** metrics
2. **OOD-test** metrics
3. **Relative degradation** from IID to OOD

---

## 4. Submission Format

Participants must generate prediction files (JSONL recommended) for each split:

**File**: `pred_{split}.jsonl`

Each line must contain:

```json
{
  "index": 12,
  "pred_R_m": 0.123,
  "pred_center_x_px": 255.1,
  "pred_center_y_px": 260.7
}
```

| Field | Type | Description |
|-------|------|-------------|
| `index` | int | Matches the index in labels |
| `pred_R_m` | float | Predicted curvature radius (meters) |
| `pred_center_x_px` | float | Predicted center x-coordinate (pixels) |
| `pred_center_y_px` | float | Predicted center y-coordinate (pixels) |

---

## 5. Metrics and Statistics

### Curvature Radius Regression

- **Relative Error**: `|R̂ - R| / R`
- **Summary Statistics**: mean, median (p50), p95, max

### Center Localization

- **Euclidean Pixel Error**: `√[(x̂₀ - x₀)² + (ŷ₀ - y₀)²]`
- **Summary Statistics**: mean, p50, p95, max

### Statistical Requirements (for Top-tier Publications)

1. Report **95% confidence intervals** (bootstrap recommended)
2. For method comparisons, report **significance tests** (paired t-test or Wilcoxon signed-rank)
3. Report results across **multiple random seeds** (≥3 runs)

---

## 6. Baseline Methods

### Traditional Methods (Non-learning)

| Method | Description |
|--------|-------------|
| **RadialFit** | Radial averaging → peak detection → r²-m linear fit |
| **HoughCircle** | Hough circle transform for ring detection |
| **FFT-based** | Frequency domain analysis of fringe patterns |

### Deep Learning Methods

| Method | Description |
|--------|-------------|
| **ResNet-Regressor** | ResNet-18/50 backbone + regression head |
| **U-Net** | Encoder-decoder for phase/center map prediction |
| **Physics-Informed NN** | Incorporates interference physics as loss constraints |

---

## 7. Reproducibility Checklist

- [ ] Fixed random seed (`seed` in config)
- [ ] Exact library versions (`requirements.txt`)
- [ ] Dataset checksum (`sha256` of images and labels)
- [ ] Training hyperparameters logged
- [ ] Evaluation script version specified

---

## 8. Citation

If you use this benchmark, please cite:

```bibtex
@misc{newtonringsbench2025,
  title={NewtonRingsBench: A Physics-Grounded Benchmark for Newton's Rings Parameter Inversion},
  author={Anonymous},
  year={2025},
  note={https://github.com/xxx/NewtonRingsBench}
}
```

---

## Changelog

- **v1.0** (2025-XX): Initial release with T1/T2 tasks, IID/OOD splits, three light modes
