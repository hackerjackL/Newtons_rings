# NewtonRingsBench Evaluation Framework

This directory contains the evaluation framework for the Newton's Rings benchmark.

## Files

- **`PROTOCOL.md`**: Complete benchmark protocol specification
- **`evaluate.py`**: Evaluation script for computing metrics

## Quick Start

```bash
# 1) Generate a v3 dataset (paired RAW/sRGB + taxonomy splits)
#    Example config: configs/vis512_v3_multidomain_benchmark.yaml
python generate_dataset.py --config configs/vis512_v3_multidomain_benchmark.yaml

# 2) Run a baseline on a chosen observation track
python baselines/run_baseline.py --method radial_fit --dataset_dir out/vis512_v3_multidomain --output_dir preds_srgb --track srgb

# 3) Evaluate metrics (T1/T2/T3/T4) with per-domain breakdown
python benchmark/evaluate.py --dataset_dir out/vis512_v3_multidomain --pred_dir preds_srgb --output results/eval_srgb.json

# 4) Cross-Track protocol view (train RAW -> test sRGB)
python tools/make_protocol_view.py --dataset_dir out/vis512_v3_multidomain --preset raw2srgb
python baselines/run_baseline.py --method radial_fit --dataset_dir out/vis512_v3_multidomain --labels_dir out/vis512_v3_multidomain/views/raw2srgb/labels --output_dir preds_raw2srgb --track image --protocol raw2srgb --train_track raw
python benchmark/evaluate.py --dataset_dir out/vis512_v3_multidomain --labels_dir out/vis512_v3_multidomain/views/raw2srgb/labels --pred_dir preds_raw2srgb --output results/eval_raw2srgb.json
```

## Prediction Format

Predictions must be in JSONL format with one file per split:

```
preds/
├── pred_train.jsonl
├── pred_val.jsonl
└── pred_test_*.jsonl
```

Each line must contain:

```json
{
  "index": 0,
  "pred_R_m": 0.523,
  "pred_center_x_px": 255.5,
  "pred_center_y_px": 260.2,
  "pred_ring_radii_px": [31.2, 44.8, 54.1],
  "t4_match_tol_px": 2.0
}
```

## Metrics

### Curvature Radius (T1)

| Metric | Formula |
|--------|---------|
| Relative Error | \|R̂ - R\| / R |

### Center Localization (T2)

| Metric | Formula |
|--------|---------|
| Euclidean Error | √[(x̂₀ - x₀)² + (ŷ₀ - y₀)²] |

### Ring radii sequence (T3, optional)

- MAE between `pred_ring_radii_px` and analytic ring radii list (first K)

### Fringe detection (T4, benchmark-grade)

- Precision/Recall/F1 by matching `pred_ring_radii_px` to `fringe_gt.rings_in_fov` within tolerance

### Summary Statistics

For each metric, we report:
- **mean**: Average
- **p50**: Median
- **p95**: 95th percentile
- **max**: Maximum

## Output Format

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
      }
    }
  }
}
```

## Reporting Requirements

For top-tier publications, include:

1. **IID vs OOD comparison** with degradation ratio
2. **95% confidence intervals** (bootstrap recommended)
3. **Per-domain taxonomy breakdown** (light/cam/optics/isp/sensor_instance) and Cross-Track views
4. **Significance tests** for method comparisons

See `PROTOCOL.md` for complete guidelines.

