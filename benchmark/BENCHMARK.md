# NewtonRingsBench v3.0 — Benchmark Protocol

This protocol defines a **top-tier Newton's Rings simulation benchmark** for publication-grade research. The core is not a fixed wavelength, but:

- **Physics-imaging closed-loop forward model**: Physics → Spectrum (coherence/spectral integration) → Camera QE → Sensor (RAW) → ISP (sRGB)
- **Multi-track, same GT**: Robust generalization and low data efficiency of the same physical GT under RAW / sRGB / FFT / (optional) Sequence tracks
- **Diagnosable domain shift (OOD taxonomy)**: Interpretable shift along semantic domains (light/cam/optics/isp/sensor_instance)
- **Shortcut prevention protocol**: instance-disjoint + Cross-Track + controllable nuisance, preventing models from "memorizing answers/fingerprints"

---

## 1. Dataset Organization (v3, Paired Multi-Track)

Each dataset directory (`DATASET_DIR`) should contain:

```
DATASET_DIR/
├── images_raw/{train,val,test_*}/*.png        # 16-bit PNG (packed RAW DN, see obs_meta.raw)
├── images_srgb/{train,val,test_*}/*.png       # 8-bit PNG (ISP-processed sRGB)
├── images_fft/{train,val,test_*}/*.png        # (Optional) 8-bit PNG (log-spectrum)
├── sequences_srgb/{train,val,test_*}/000123/0000.png  # (Optional) Temporal frames
├── sequences_raw/{train,val,test_*}/000123/0000.png   # (Optional) Temporal frames
├── labels/{split}.jsonl
├── dataset_config_resolved.yaml
└── manifest.json
```

### v3 Splits (Taxonomy)

v3 recommends **directory-as-protocol** diagnosable test splits (example):

- `train`, `val`, `test_iid`
- `test_ood_light_type`, `test_ood_light_bandwidth`, `test_ood_light_shape`
- `test_ood_cam`
- `test_ood_optics`
- `test_ood_isp`
- `test_ood_sensor_instance`
- `test_ood_compound` (multi-domain compound shift)

The `splits` field in `manifest.json` lists the actual existing splits and sample counts.

---

## 2. Label Specification (Label Schema, JSONL)

Each line is one sample and must contain:

| Field | Type | Description |
|-------|------|-------------|
| `split` | string | Split name (supports v3 named splits) |
| `index` | int | 0-based index within split |
| `seed` | int | Per-sample random seed (reproducible) |
| `image` | string | **Current observation path for evaluation** (used for Cross-Track view) |
| `images` | dict | Multi-track path mapping: `{"raw": "...", "srgb": "...", "fft": "..."}` |
| `layer` | string | `L0/L1/L2` (usually `L2`) |
| `policy` | string | `iid/ood` (or `unknown`) |
| `sim_params` | dict | Generation parameters (contains physical GT and nuisance; see "Allowed Inputs/Shortcut Prevention") |
| `domains` | dict | **Diagnosable domain labels** (v3 mandatory) |
| `obs_meta` | dict | **Observation semantic metadata** (RAW/ISP/FFT semantics, v3 mandatory) |

### 2.1 Physical GT (Required Fields in `sim_params`)

- `curvature_radius_m`: Curvature radius \(R\)
- `center_dx_px`, `center_dy_px`: Center offset (relative to image center)
- `pixel_size_m`, `image_height`, `image_width`
- `refractive_index`
- `wavelength_m`: **Effective reference wavelength** (for family/SPD, recorded as center of sampled spectrum)

Center coordinate definition:

```
x0 = (W - 1) / 2 + center_dx_px
y0 = (H - 1) / 2 + center_dy_px
```

### 2.2 Diagnosable Domain Labels (`domains.*`)

Recommended fields (extensible, but meanings must be stable):

- `domains.light`:
  - `family_id` (semantic type, e.g., `halogen/led_white/led_narrowband/sodium`)
  - `shape` (e.g., `gaussian/multipeak/lorentzian`)
  - `bandwidth_bin` (discrete bucket, e.g., `narrow/medium/broad`, only for grouped reporting)
  - `spectrum_id` (stable id)
  - `sha256` (sampled spectrum meta hash or CSV hash)
  - `anchor` (bool, whether belongs to anchor domain, e.g., 589.3nm sodium lamp line)
- `domains.cam`:
  - `family_id` / `profile_id` (Cam-A/B/C, etc.)
  - `qe_source` (builtin/csv)
  - `qe_sha256` (when csv)
- `domains.sensor`:
  - `sensor` (bayer/none)
  - `cfa_pattern`
  - `instance_id` (for instance-disjoint)
- `domains.optics`: `psf_model` (gaussian/airy), etc.
- `domains.isp`: `tone_curve/jpg/sharpen` strategy id (for OOD-ISP)
- `domains.track`: Current input track (`raw/srgb/fft/image`, for view)

### 2.3 Observation Semantic Metadata (`obs_meta.*`)

RAW track (`obs_meta.raw`) must record:

- `adc_bit_depth`
- `black_level_dn`
- `gain_e_per_dn`
- `full_well_e`
- `pack_16bit` (bool)
- `pack_shift` (e.g., left shift bits for 12-bit packed to uint16)

sRGB track (`obs_meta.srgb`) must record ISP strategy (tone/gamma/sharpen/jpeg, etc.) for OOD-ISP diagnosability.

FFT track (`obs_meta.fft`) should record: input source (raw/srgb), whether log-spectrum, normalization method, etc.

---

## 3. Task System (Tasks)

### T1: Curvature Radius Regression (R regression)
- **Input**: Single-frame observation (track specified by protocol)
- **Output**: `pred_R_m`
- **GT**: `sim_params.curvature_radius_m`

### T2: Center Localization (Center)
- **Input**: Single-frame observation
- **Output**: `pred_center_x_px`, `pred_center_y_px`
- **GT**: Derived from `center_dx_px/center_dy_px`

### T3: Ring Radius Sequence Reconstruction (Ring radii sequence)
- **Input**: Single-frame observation
- **Output**: `pred_ring_radii_px` (ascending list, pixel radius)
- **GT**: `ring_radii_px.rings[*].r_px` (or axis-aware version)

### T4: Fringe Detection/Effective Fringe Evaluation (Fringe detection)
Defined as "radius set detection" form (lightweight but publication-grade):
- **Output**: Same as `pred_ring_radii_px`
- **Evaluation**: Tolerance matching with `fringe_gt.rings_in_fov[*].r_eq_px` to get Precision/Recall/F1
- **Diagnosis**: `fringe_gt.coherence` provides coherence envelope derived from spectral integration (explains high-order ring disappearance)
- **Measurability stratification (v3+ strongly recommended)**: `fringe_gt.measurability` based on
  \(V_\mathrm{eff}(m)=\texttt{visibility}\times|\text{spectral\_integral}(m)|\)
  aggregates in-FOV rings and buckets (good/medium/weak/unmeasurable). Main results must at least provide
  `by_measurability_bin` stratification to avoid "geometrically has rings but physically unmeasurable" samples polluting main statistics.

(Optional stronger version) Pixel-level mask / radial peak position sequence can be added in future versions.

---

## 4. Cross-Track Protocol (RAW↔sRGB)

Cross-Track does not copy images, only rewrites `image` field through "view labels":

```
DATASET_DIR/
  views/
    raw2srgb/
      labels/{split}.jsonl   # image points to train/val=raw, test*=srgb
      manifest.json
      protocol.json
```

Generation:

```bash
python tools/make_protocol_view.py --dataset_dir DATASET_DIR --preset raw2srgb
python tools/make_protocol_view.py --dataset_dir DATASET_DIR --preset srgb2raw
```

During evaluation, run baseline/evaluate on `--labels_dir DATASET_DIR/views/<name>/labels`.

### 4.1 Low Data Efficiency (Few-shot) Protocol (P1)

Under the condition of keeping split semantics unchanged, deterministically subsample the training set through view:

```bash
# Example: Training set uses only 100 images (val/test unchanged), record selected index list to view/manifest.json
python tools/make_protocol_view.py --dataset_dir DATASET_DIR --name raw2srgb_100 --preset raw2srgb --limit train=100 --limit_seed 2025
```

Recommended reporting: Performance curves for train={50,100,200,500,...} (same `limit_seed` ensures reproducibility).

---

## 5. Shortcut Prevention and Allowed Inputs (Top-tier Strong Constraints)

To ensure benchmark scientific rigor and comparability, **methods by default only allow using observations and necessary public constants**:

- **Allowed inputs (default)**:
  - Observation images (track pointed to by `image`)
  - `pixel_size_m`, `image_width/height` (geometric constants)
  - (Optional) `refractive_index` and `wavelength_m`: If task setting is "known experimental conditions", can be provided as public constants

- **Prohibited/not recommended as model inputs** (only for evaluation and diagnosis):
  - Fields in `sim_params` other than public constants (e.g., `curvature_radius_m`, noise/ISP/spectral sampling parameters, etc.)
  - `domains.*` and `obs_meta.*` (these are for per-domain reporting and reproduction, should not be fed to models to "cheat")

Additionally must adopt:

- **instance-disjoint**: train/val/test `domains.sensor.instance_id` do not overlap (prevent camera fingerprint leakage)
- **Per-domain grouped reporting**: All main results must be aggregated grouped by taxonomy splits and `domains.*`

---

## 6. Submission Format (Predictions)

One `pred_{split}.jsonl` per split, each line contains:

```json
{
  "index": 12,
  "pred_R_m": 0.123,
  "pred_center_x_px": 255.1,
  "pred_center_y_px": 260.7,
  "pred_ring_radii_px": [31.2, 44.8, 54.1],
  "t4_match_tol_px": 2.0
}
```

---

## 7. Statistics and Reporting Requirements (Top-tier)

- IID vs each OOD sub-domain (type/bandwidth/shape/cam/optics/isp/sensor_instance) reported separately
- Cross-Track (raw2srgb / srgb2raw) reported separately
- 95% CI (bootstrap recommended) + ≥3 seeds stability
- Must report failure cases (Top-K outliers) and align with `domains.*` to locate domain shift source
- Must report **measurability stratification** (`by_measurability_bin`), and clearly state in paper:
  - Which failures come from *coherence-limited* (coherence decay caused by spectral bandwidth/shape)
  - Which failures come from *non-coherence* factors (visibility/noise/PSF/ISP, etc.)

---

## 8. Quick Start

### Generate Dataset

```bash
# Recommended (paper-grade taxonomy-tree, pure splits)
python generate_dataset.py --config configs/vis512_v3_taxonomy_tree_benchmark.yaml

# Or run the full release pipeline (dataset + cross-track views + checksums + physics report)
python tools/release_benchmark.py --config configs/vis512_v3_taxonomy_tree_benchmark.yaml --workers 4
```

### Run Baseline

```bash
python baselines/run_baseline.py --method radial_fit --dataset_dir out/vis512_v3_taxonomy --output_dir preds_srgb --track srgb
```

### Evaluate Metrics

```bash
python benchmark/evaluate.py --dataset_dir out/vis512_v3_taxonomy --pred_dir preds_srgb --output results/eval_srgb.json
```

### Cross-Track Protocol View

```bash
# Train RAW -> Test sRGB
python tools/make_protocol_view.py --dataset_dir out/vis512_v3_taxonomy --preset raw2srgb
python baselines/run_baseline.py --method radial_fit --dataset_dir out/vis512_v3_taxonomy --labels_dir out/vis512_v3_taxonomy/views/raw2srgb/labels --output_dir preds_raw2srgb --track image --protocol raw2srgb --train_track raw
python benchmark/evaluate.py --dataset_dir out/vis512_v3_taxonomy --labels_dir out/vis512_v3_taxonomy/views/raw2srgb/labels --pred_dir preds_raw2srgb --output results/eval_raw2srgb.json

# Cross-Track matrix (raw2srgb + srgb2raw) for taxonomy trees
python tools/make_cross_track_matrix.py --dataset_dir out/vis512_v3_taxonomy_tree
```

---

## 9. Metrics

### Curvature Radius (T1)

| Metric | Formula |
|--------|---------|
| Relative Error | \|R̂ - R\| / R |

### Center Localization (T2)

| Metric | Formula |
|--------|---------|
| Euclidean Error | √[(x̂₀ - x₀)² + (ŷ₀ - y₀)²] |

### Ring Radii Sequence (T3, optional)

- MAE between `pred_ring_radii_px` and analytic ring radii list (first K)

### Fringe Detection (T4, benchmark-grade)

- Precision/Recall/F1 by matching `pred_ring_radii_px` to `fringe_gt.rings_in_fov` within tolerance

### Summary Statistics

For each metric, we report:
- **mean**: Average
- **p50**: Median
- **p95**: 95th percentile
- **max**: Maximum

---

## 10. Output Format

```json
{
  "dataset_dir": "out/vis512_v3_multidomain",
  "splits": {
    "test_iid": {
      "overall": {
        "R_rel_err": {"mean": 0.05, "p50": 0.03, "p95": 0.12, "max": 0.25},
        "center_px_err": {"mean": 2.1, "p50": 1.8, "p95": 5.2, "max": 12.3}
      },
      "by_light_mode": {
        "family": {...}
      },
      "by_policy": {
        "iid": {...},
        "ood": {...}
      },
      "by_view_track": {
        "raw": {...},
        "srgb": {...}
      },
      "by_measurability_bin": {
        "good": {...},
        "medium": {...},
        "weak": {...}
      }
    }
  }
}
```

---

## 11. Changelog

- **v3.0**: Paired RAW/sRGB + diagnosable OOD taxonomy + Cross-Track views + T1–T4 + obs_meta/domains specification

---

**Protocol Version**: v3.0  
**Target Publications**: Optica + TPAMI  
**Last Updated**: 2025-12-19
