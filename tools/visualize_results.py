#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Results Visualization Tool (Publication-Grade)

Generates publication-quality visualizations from evaluation results:
- Performance comparison bar charts
- Domain shift performance curves (IID → OOD)
- Scatter plots (predicted vs ground truth)
- Error distribution histograms
- Measurability stratification analysis

Design principles:
- Closed-loop: Input validation → Processing → Output → Verification
- Robustness: Error handling, missing data handling
- Publication-grade: Professional styling, high-resolution output

Usage:
    python tools/visualize_results.py \
      --eval_result results/eval_radial_fit.json \
      --output_dir results/visualizations
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import seaborn as sns
    HAS_VIS = True
except ImportError:
    HAS_VIS = False
    print("[ERROR] matplotlib/seaborn required. Install with: pip install matplotlib seaborn")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_eval_result(file_path: Path) -> Dict[str, Any]:
    """Load evaluation result JSON with validation."""
    if not file_path.exists():
        raise FileNotFoundError(f"Evaluation result file not found: {file_path}")
    
    try:
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {file_path}: {e}")
    
    if not isinstance(data, dict) or "splits" not in data:
        raise ValueError(f"Invalid evaluation result format in {file_path}")
    
    return data


def _extract_metric_value(
    split_data: Dict[str, Any],
    metric_name: str,
    stat: str = "mean",
    group: str = "overall"
) -> Optional[float]:
    """Extract metric value with robust error handling."""
    try:
        group_data = split_data.get(group, {})
        if not isinstance(group_data, dict):
            return None
        
        metric_data = group_data.get(metric_name, {})
        if not isinstance(metric_data, dict):
            return None
        
        value = metric_data.get(stat)
        return float(value) if value is not None else None
    except (ValueError, TypeError, KeyError):
        return None


def _setup_publication_style():
    """Configure matplotlib for publication-quality figures."""
    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'axes.linewidth': 0.8,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'legend.frameon': True,
        'legend.fancybox': True,
        'legend.shadow': False,
        'legend.framealpha': 0.9,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
    })
    sns.set_style("whitegrid", {
        'grid.color': '.8',
        'grid.linestyle': '-',
        'grid.linewidth': 0.5,
    })


def _plot_performance_by_split(
    eval_data: Dict[str, Any],
    metric: str,
    output_path: Path,
    group: str = "overall"
) -> None:
    """Plot performance across splits."""
    splits = list(eval_data.get("splits", {}).keys())
    if not splits:
        print(f"  [WARN] No splits found for {metric}")
        return
    
    values = []
    errors_lower = []
    errors_upper = []
    
    for split in splits:
        split_data = eval_data["splits"][split]
        mean_val = _extract_metric_value(split_data, metric, "mean", group)
        
        if mean_val is not None:
            values.append(mean_val)
            # Try to get p50 for error bars (or use mean as fallback)
            p50 = _extract_metric_value(split_data, metric, "p50", group)
            if p50 is not None:
                errors_lower.append(max(0, mean_val - p50))
                errors_upper.append(max(0, p50 - mean_val))
            else:
                errors_lower.append(0)
                errors_upper.append(0)
        else:
            values.append(0)
            errors_lower.append(0)
            errors_upper.append(0)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(splits))
    bars = ax.bar(x, values, alpha=0.7, color='steelblue', edgecolor='black', linewidth=0.5)
    
    # Add error bars if available
    if any(e > 0 for e in errors_lower + errors_upper):
        ax.errorbar(x, values, yerr=[errors_lower, errors_upper], 
                   fmt='none', color='black', capsize=3, capthick=0.8, elinewidth=0.8)
    
    ax.set_xlabel("Split", fontweight="bold")
    ax.set_ylabel(metric.replace("_", " ").title(), fontweight="bold")
    ax.set_title(f"{metric.replace('_', ' ').title()} by Split", fontweight="bold", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ").title() for s in splits], rotation=45, ha="right")
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, values)):
        if val > 0:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}',
                   ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  [OK] Saved: {output_path.name}")


def _plot_domain_shift_curve(
    eval_data: Dict[str, Any],
    metric: str,
    output_path: Path
) -> None:
    """Plot domain shift performance curve (IID → OOD)."""
    splits = list(eval_data.get("splits", {}).keys())
    
    # Separate IID and OOD splits
    iid_splits = [s for s in splits if "iid" in s.lower() or s in ["train", "val"]]
    ood_splits = [s for s in splits if "ood" in s.lower() or (s.startswith("test") and "iid" not in s.lower())]
    
    if not iid_splits and not ood_splits:
        print(f"  [WARN] Cannot identify IID/OOD splits for domain shift curve")
        return
    
    # Get values
    iid_values = []
    ood_values = []
    
    for split in iid_splits:
        val = _extract_metric_value(eval_data["splits"][split], metric, "mean")
        if val is not None:
            iid_values.append(val)
    
    for split in ood_splits:
        val = _extract_metric_value(eval_data["splits"][split], metric, "mean")
        if val is not None:
            ood_values.append(val)
    
    if not iid_values and not ood_values:
        print(f"  [WARN] No valid values for domain shift curve")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot IID baseline
    if iid_values:
        iid_mean = np.mean(iid_values)
        ax.axhline(y=iid_mean, color='green', linestyle='--', linewidth=1.5, 
                  label=f'IID Mean ({iid_mean:.4f})', alpha=0.7)
    
    # Plot OOD values
    if ood_values:
        x_ood = np.arange(len(ood_values))
        ax.plot(x_ood, ood_values, 'o-', color='red', linewidth=2, 
               markersize=8, label='OOD Splits', alpha=0.8)
        
        # Add split labels
        for i, (x, y, split) in enumerate(zip(x_ood, ood_values, ood_splits)):
            ax.annotate(split.replace("_", " ").title(), 
                       (x, y), textcoords="offset points", 
                       xytext=(0, 10), ha='center', fontsize=8)
    
    ax.set_xlabel("OOD Domain", fontweight="bold")
    ax.set_ylabel(metric.replace("_", " ").title(), fontweight="bold")
    ax.set_title(f"Domain Shift Analysis: {metric.replace('_', ' ').title()}", 
                fontweight="bold", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  [OK] Saved: {output_path.name}")


def _plot_measurability_stratification(
    eval_data: Dict[str, Any],
    metric: str,
    output_path: Path
) -> None:
    """Plot performance by measurability bins."""
    splits = list(eval_data.get("splits", {}).keys())
    
    bins = ["good", "medium", "weak", "unmeasurable"]
    bin_values = {bin_name: [] for bin_name in bins}
    bin_splits = {bin_name: [] for bin_name in bins}
    
    for split in splits:
        split_data = eval_data["splits"].get(split, {})
        meas_data = split_data.get("by_measurability_bin", {})
        
        for bin_name in bins:
            if bin_name in meas_data:
                val = _extract_metric_value(meas_data, metric, "mean", bin_name)
                if val is not None:
                    bin_values[bin_name].append(val)
                    bin_splits[bin_name].append(split)
    
    # Filter out empty bins
    bins = [b for b in bins if bin_values[b]]
    if not bins:
        print(f"  [WARN] No measurability data found")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(bins))
    means = [np.mean(bin_values[b]) if bin_values[b] else 0 for b in bins]
    stds = [np.std(bin_values[b]) if bin_values[b] else 0 for b in bins]
    
    bars = ax.bar(x, means, yerr=stds, alpha=0.7, capsize=5, 
                  color=['green', 'yellow', 'orange', 'red'][:len(bins)],
                  edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel("Measurability Bin", fontweight="bold")
    ax.set_ylabel(metric.replace("_", " ").title(), fontweight="bold")
    ax.set_title(f"{metric.replace('_', ' ').title()} by Measurability", 
                fontweight="bold", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([b.title() for b in bins])
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std,
               f'{mean:.4f}',
               ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  [OK] Saved: {output_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Results Visualization Tool (Publication-Grade)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate all visualizations
  python tools/visualize_results.py \\
    --eval_result results/eval_radial_fit.json \\
    --output_dir results/visualizations

  # Generate specific visualizations
  python tools/visualize_results.py \\
    --eval_result results/eval_radial_fit.json \\
    --output_dir results/visualizations \\
    --plots performance domain_shift measurability
        """
    )
    parser.add_argument(
        "--eval_result",
        type=str,
        required=True,
        help="Path to evaluation result JSON file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for visualizations"
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=["R_rel_err", "center_px_err"],
        help="Metrics to visualize (default: R_rel_err, center_px_err)"
    )
    parser.add_argument(
        "--plots",
        type=str,
        nargs="+",
        default=["performance", "domain_shift", "measurability"],
        choices=["performance", "domain_shift", "measurability"],
        help="Types of plots to generate"
    )
    
    args = parser.parse_args()
    
    # Input validation
    eval_path = Path(args.eval_result).resolve()
    if not eval_path.exists():
        print(f"[ERROR] Evaluation result file not found: {eval_path}")
        sys.exit(1)
    
    # Load evaluation result
    print("[INFO] Loading evaluation result...")
    try:
        eval_data = _load_eval_result(eval_path)
        print(f"  [OK] Loaded: {eval_path}")
    except Exception as e:
        print(f"  [ERROR] Failed to load: {e}")
        sys.exit(1)
    
    # Setup publication style
    _setup_publication_style()
    
    # Create output directory
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    print("[INFO] Generating visualizations...")
    
    for metric in args.metrics:
        print(f"\n[INFO] Processing metric: {metric}")
        
        if "performance" in args.plots:
            plot_path = output_dir / f"performance_{metric}.png"
            try:
                _plot_performance_by_split(eval_data, metric, plot_path)
            except Exception as e:
                print(f"  [ERROR] Failed to generate performance plot: {e}")
        
        if "domain_shift" in args.plots:
            plot_path = output_dir / f"domain_shift_{metric}.png"
            try:
                _plot_domain_shift_curve(eval_data, metric, plot_path)
            except Exception as e:
                print(f"  [ERROR] Failed to generate domain shift plot: {e}")
        
        if "measurability" in args.plots:
            plot_path = output_dir / f"measurability_{metric}.png"
            try:
                _plot_measurability_stratification(eval_data, metric, plot_path)
            except Exception as e:
                print(f"  [ERROR] Failed to generate measurability plot: {e}")
    
    # Verification
    print("\n[INFO] Verification:")
    generated_files = list(output_dir.glob("*.png"))
    for f in generated_files:
        if f.exists() and f.stat().st_size > 0:
            print(f"  [OK] {f.name} ({f.stat().st_size} bytes)")
        else:
            print(f"  [WARN] {f.name} missing or empty")
    
    print(f"\n[DONE] Visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()

