# NewtonRingsBench Evaluation Framework

This directory contains the evaluation framework for the Newton's Rings benchmark.

## Files

- **`PROTOCOL.md`**: Complete benchmark protocol specification
- **`evaluate.py`**: Evaluation script for computing metrics

## Quick Start

```bash
# Run evaluation
python benchmark/evaluate.py \
    --dataset_dir out/vis512_narrowband \
    --pred_dir preds/

# Save report to file
python benchmark/evaluate.py \
    --dataset_dir out/vis512_narrowband \
    --pred_dir preds/ \
    --output results/eval_report.json
```

## Prediction Format

Predictions must be in JSONL format with one file per split:

```
preds/
├── pred_train.jsonl
├── pred_val.jsonl
└── pred_test.jsonl
```

Each line must contain:

```json
{
  "index": 0,
  "pred_R_m": 0.523,
  "pred_center_x_px": 255.5,
  "pred_center_y_px": 260.2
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

### Summary Statistics

For each metric, we report:
- **mean**: Average
- **p50**: Median
- **p95**: 95th percentile
- **max**: Maximum

## Output Format

```json
{
  "dataset_dir": "out/vis512_narrowband",
  "splits": {
    "test": {
      "overall": {
        "R_rel_err": {"mean": 0.05, "p50": 0.03, "p95": 0.12, "max": 0.25},
        "center_px_err": {"mean": 2.1, "p50": 1.8, "p95": 5.2, "max": 12.3}
      },
      "by_light_mode": {
        "narrowband": {...}
      },
      "by_policy": {
        "iid": {...},
        "ood": {...}
      }
    }
  }
}
```

## Reporting Requirements

For top-tier publications, include:

1. **IID vs OOD comparison** with degradation ratio
2. **95% confidence intervals** (bootstrap recommended)
3. **Per-light-mode breakdown** if using multiple modes
4. **Significance tests** for method comparisons

See `PROTOCOL.md` for complete guidelines.

