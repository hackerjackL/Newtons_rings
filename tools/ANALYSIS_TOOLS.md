# Analysis Tools Documentation

This document describes the publication-grade analysis tools for NewtonRingsBench.

## Overview

Three main tools provide complete analysis workflow:

1. **compare_baselines.py** - Baseline comparison reports (LaTeX tables, charts, statistics)
2. **visualize_results.py** - Result visualizations (performance plots, domain shift curves)
3. **visualize_failures.py** - Failure case analysis (montages, reports)

All tools follow **closed-loop** design principles:
- **Input Validation**: Verify inputs before processing
- **Robust Processing**: Handle errors, missing data, edge cases
- **Output Verification**: Verify generated files are valid
- **Publication-Grade**: Rigorous statistics, professional visualizations

---

## 1. Baseline Comparison Tool

### Purpose
Compare multiple baseline methods across splits and domains, generate publication-ready tables and charts.

### Usage

```bash
# Basic comparison
python tools/compare_baselines.py \
  --eval_results results/eval_radial_fit.json results/eval_hough_circles.json \
  --method_names "Radial Fit" "Hough Circles" \
  --output_dir results/comparison

# Full comparison with all metrics
python tools/compare_baselines.py \
  --eval_results results/eval_*.json \
  --method_names "Radial Fit" "Hough Circles" "FFT Analysis" "Least Squares" \
  --metrics R_rel_err center_px_err t4_fringe_f1 \
  --stats mean p50 p95 \
  --output_dir results/comparison
```

### Inputs
- `--eval_results`: One or more JSON files from `benchmark/evaluate.py`
- `--method_names`: Method names (must match number of eval_results)
- `--output_dir`: Output directory

### Outputs
- `table_{metric}_{stat}.tex`: LaTeX tables for each metric/stat combination
- `comparison_{metric}.png`: Bar charts comparing methods
- `statistical_report.json`: Statistical analysis (pairwise comparisons, effect sizes)

### Features
- **LaTeX Tables**: Ready for paper inclusion
- **Statistical Tests**: Pairwise comparisons with effect sizes
- **Bootstrap CIs**: Confidence intervals for metrics
- **Robust Error Handling**: Handles missing data gracefully

---

## 2. Results Visualization Tool

### Purpose
Generate publication-quality visualizations from evaluation results.

### Usage

```bash
# Generate all visualizations
python tools/visualize_results.py \
  --eval_result results/eval_radial_fit.json \
  --output_dir results/visualizations

# Generate specific plot types
python tools/visualize_results.py \
  --eval_result results/eval_radial_fit.json \
  --output_dir results/visualizations \
  --plots performance domain_shift measurability \
  --metrics R_rel_err center_px_err
```

### Inputs
- `--eval_result`: Single JSON file from `benchmark/evaluate.py`
- `--output_dir`: Output directory
- `--plots`: Plot types (performance, domain_shift, measurability)
- `--metrics`: Metrics to visualize

### Outputs
- `performance_{metric}.png`: Performance bar charts by split
- `domain_shift_{metric}.png`: Domain shift curves (IID → OOD)
- `measurability_{metric}.png`: Performance by measurability bins

### Features
- **Publication Styling**: High-resolution, professional appearance
- **Error Bars**: Confidence intervals where available
- **Domain Analysis**: IID vs OOD performance visualization
- **Measurability Stratification**: Performance by measurability bins

---

## 3. Failure Case Visualization Tool

### Purpose
Identify and visualize failure cases (high error samples) with detailed analysis.

### Usage

```bash
# Basic failure analysis
python tools/visualize_failures.py \
  --eval_result results/eval_radial_fit.json \
  --pred_dir runs/probes_srgb/preds/radial_fit \
  --dataset_dir out/vis512_v4_publication_mini \
  --output_dir results/failures

# Customized analysis
python tools/visualize_failures.py \
  --eval_result results/eval_radial_fit.json \
  --pred_dir runs/probes_srgb/preds/radial_fit \
  --dataset_dir out/vis512_v4_publication_mini \
  --output_dir results/failures \
  --error_threshold 0.2 \
  --max_failures 27 \
  --grid_size 3 3
```

### Inputs
- `--eval_result`: Evaluation result JSON
- `--pred_dir`: Directory with prediction JSONL files
- `--dataset_dir`: Dataset directory with images and labels
- `--error_threshold`: Relative error threshold (default: 0.1)
- `--max_failures`: Max failures per split (default: 9)
- `--grid_size`: Montage grid size (default: 3x3)

### Outputs
- `failures_{split}.png`: Image montages of failure cases per split
- `failure_report.json`: Detailed failure analysis report

### Features
- **Failure Identification**: Automatic detection of high-error samples
- **Image Montages**: 3x3 grids with annotations (predicted vs GT)
- **Domain Stratification**: Failure analysis by domain and measurability
- **Detailed Reports**: JSON reports with statistics

---

## Complete Workflow Example

### Step 1: Run Baselines
```bash
# Run all baselines
python tools/run_probes.py \
  --dataset_dir out/vis512_v4_publication_mini \
  --methods radial_fit,hough_circles,fft_analysis,least_squares_fit \
  --track srgb \
  --out_dir runs/probes_srgb
```

### Step 2: Evaluate Results
```bash
# Evaluate each method
for method in radial_fit hough_circles fft_analysis least_squares_fit; do
  python benchmark/evaluate.py \
    --dataset_dir out/vis512_v4_publication_mini \
    --pred_dir runs/probes_srgb/preds/$method \
    --output results/eval_$method.json
done
```

### Step 3: Compare Baselines
```bash
python tools/compare_baselines.py \
  --eval_results results/eval_radial_fit.json \
                   results/eval_hough_circles.json \
                   results/eval_fft_analysis.json \
                   results/eval_least_squares_fit.json \
  --method_names "Radial Fit" "Hough Circles" "FFT Analysis" "Least Squares" \
  --output_dir results/comparison
```

### Step 4: Visualize Results
```bash
# Visualize each method
for method in radial_fit hough_circles fft_analysis least_squares_fit; do
  python tools/visualize_results.py \
    --eval_result results/eval_$method.json \
    --output_dir results/visualizations/$method
done
```

### Step 5: Analyze Failures
```bash
# Analyze failures for each method
for method in radial_fit hough_circles fft_analysis least_squares_fit; do
  python tools/visualize_failures.py \
    --eval_result results/eval_$method.json \
    --pred_dir runs/probes_srgb/preds/$method \
    --dataset_dir out/vis512_v4_publication_mini \
    --output_dir results/failures/$method
done
```

---

## Closed-Loop Verification

All tools include built-in verification:

1. **Input Validation**: Check file existence, format validity
2. **Processing Validation**: Handle errors gracefully, log warnings
3. **Output Verification**: Verify generated files exist and are non-empty
4. **Error Reporting**: Clear error messages with suggestions

Example verification output:
```
[INFO] Verification:
  [OK] table_R_rel_err_mean.tex (1234 bytes)
  [OK] comparison_R_rel_err.png (45678 bytes)
  [OK] statistical_report.json (5678 bytes)
```

---

## Robustness Features

### Error Handling
- Missing files: Clear error messages
- Invalid JSON: Detailed parsing errors
- Missing data: Graceful degradation (use defaults, skip missing)
- Image loading: Fallback to placeholders

### Edge Cases
- Empty splits: Skip gracefully
- No failures: Informative messages
- Single method: Handle comparison edge cases
- Missing metrics: Skip unavailable metrics

### Data Validation
- Type checking: Verify data types
- Range validation: Check value ranges
- Structure validation: Verify JSON structure
- Consistency checks: Verify data consistency

---

## Publication-Grade Features

### Statistics
- Bootstrap confidence intervals
- Statistical significance tests (Mann-Whitney U, t-test)
- Effect size calculations (Cohen's d, rank-biserial)
- Multiple comparison corrections (planned)

### Visualizations
- High-resolution output (300 DPI)
- Professional styling (serif fonts, proper spacing)
- Error bars and confidence intervals
- Publication-ready color schemes

### Tables
- LaTeX format ready for papers
- Proper formatting (toprule, midrule, bottomrule)
- Escape special characters
- Consistent number formatting

---

## Dependencies

Required packages (see `requirements.txt`):
- `matplotlib` - Visualization
- `seaborn` - Enhanced plot styling
- `pandas` - Data processing
- `scipy` - Statistical tests
- `numpy` - Numerical operations
- `Pillow` - Image processing

Install with:
```bash
pip install -r requirements.txt
```

---

## Troubleshooting

### Common Issues

1. **"matplotlib/seaborn not available"**
   - Solution: `pip install matplotlib seaborn`

2. **"Evaluation result file not found"**
   - Check file path is correct
   - Ensure `benchmark/evaluate.py` was run first

3. **"No splits found"**
   - Verify evaluation result JSON structure
   - Check that splits exist in the JSON

4. **"No failure cases found"**
   - Lower `--error_threshold`
   - Check that predictions and ground truth match

5. **"Failed to load image"**
   - Verify image paths in labels
   - Check dataset directory structure

---

## Best Practices

1. **Always verify inputs**: Check file paths before running
2. **Use consistent naming**: Keep method names consistent across tools
3. **Organize outputs**: Use separate directories for different analyses
4. **Review verification**: Check verification output for warnings
5. **Document parameters**: Keep notes on parameters used for reproducibility

---

## Future Enhancements

Planned features:
- [ ] Interactive visualizations (HTML output)
- [ ] Automated report generation (PDF)
- [ ] Batch processing scripts
- [ ] Integration with experiment tracking
- [ ] Advanced statistical tests (ANOVA, post-hoc tests)

---

**Last Updated**: 2025-12-23  
**Version**: 1.0  
**Status**: Production Ready

