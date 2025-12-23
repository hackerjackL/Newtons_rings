#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-Track Protocol Evaluation and Reporting

Automates evaluation of cross-track views (RAW↔sRGB) and generates:
- Cross-track performance comparison (CSV tables)
- Cross-track domain shift visualization
- Performance degradation analysis

Usage:
    python tools/cross_track_evaluation.py \
        --dataset_dir out/dataset \
        --method radial_fit \
        --output_dir results/cross_track
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_VIS = True
except ImportError:
    HAS_VIS = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def evaluate_cross_track_view(
    dataset_dir: Path,
    view_name: str,
    method: str,
    pred_dir: Path,
    eval_dir: Path,
    track: str = "image"
) -> Dict:
    """
    Evaluate a cross-track view.
    
    Returns:
        Dictionary with evaluation results
    """
    view_dir = dataset_dir / "views" / view_name
    if not view_dir.exists():
        raise FileNotFoundError(f"Cross-track view not found: {view_dir}")
    
    labels_dir = view_dir / "labels"
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")
    
    # Run predictions
    print(f"[{view_name}] Running predictions...")
    cmd_pred = [
        sys.executable, "tools/run_probes.py",
        "--dataset_dir", str(dataset_dir),
        "--labels_dir", str(labels_dir),
        "--methods", method,
        "--track", track,
        "--out_dir", str(pred_dir),
    ]
    
    result = subprocess.run(cmd_pred, capture_output=True, text=True, cwd=ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to run predictions for {view_name}: {result.stderr}")
    
    # Run evaluation
    eval_json = eval_dir / f"eval_{view_name}.json"
    errors_jsonl = eval_dir / f"errors_{view_name}.jsonl"
    
    print(f"[{view_name}] Running evaluation...")
    cmd_eval = [
        sys.executable, "benchmark/evaluate.py",
        "--dataset_dir", str(dataset_dir),
        "--labels_dir", str(labels_dir),
        "--pred_dir", str(pred_dir),
        "--output", str(eval_json),
        "--save_per_sample_errors", str(errors_jsonl),
    ]
    
    result = subprocess.run(cmd_eval, capture_output=True, text=True, cwd=ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to evaluate {view_name}: {result.stderr}")
    
    # Load results
    with eval_json.open("r", encoding="utf-8") as f:
        eval_data = json.load(f)
    
    return {
        "view_name": view_name,
        "eval_data": eval_data,
        "eval_json": eval_json,
        "errors_jsonl": errors_jsonl,
    }


def extract_metrics(
    eval_data: Dict,
    metric: str = "R_rel_err",
    split: str = "test_iid",
    stat: str = "mean"
) -> Optional[float]:
    """Extract metric value from evaluation data."""
    try:
        split_data = eval_data.get("splits", {}).get(split, {})
        overall = split_data.get("overall", {})
        metric_data = overall.get(metric, {})
        return float(metric_data.get(stat, float("nan")))
    except (KeyError, ValueError, TypeError):
        return None


def generate_cross_track_matrix(
    results: List[Dict],
    output_dir: Path,
    method_name: str,
    metrics: List[str] = ["R_rel_err", "center_px_err"],
    splits: List[str] = ["test_iid"]
) -> None:
    """Generate cross-track performance matrix (CSV)."""
    
    for metric in metrics:
        for split in splits:
            csv_path = output_dir / f"cross_track_matrix_{metric}_{split}.csv"
            
            # Build matrix data
            rows = []
            for result in results:
                view_name = result["view_name"]
                value = extract_metrics(result["eval_data"], metric, split, "mean")
                
                # Parse view name to extract train/test tracks
                # Format: "raw2srgb" means train=raw, test=srgb
                if "2" in view_name:
                    train_track, test_track = view_name.split("2", 1)
                else:
                    train_track = "unknown"
                    test_track = "unknown"
                
                rows.append({
                    "view": view_name,
                    "train_track": train_track,
                    "test_track": test_track,
                    "metric": metric,
                    "split": split,
                    "mean": value if value is not None else float("nan"),
                })
            
            # Write CSV
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                if rows:
                    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
            
            print(f"[INFO] Cross-track matrix saved: {csv_path}")
            
            # Also create a pivot table format
            pivot_path = output_dir / f"cross_track_pivot_{metric}_{split}.csv"
            _create_pivot_table(rows, pivot_path, metric, split)


def _create_pivot_table(
    rows: List[Dict],
    output_path: Path,
    metric: str,
    split: str
) -> None:
    """Create pivot table: train_track (rows) x test_track (columns)."""
    # Collect unique tracks
    train_tracks = sorted(set(r["train_track"] for r in rows))
    test_tracks = sorted(set(r["test_track"] for r in rows))
    
    # Build matrix
    matrix = {}
    for row in rows:
        key = (row["train_track"], row["test_track"])
        matrix[key] = row["mean"]
    
    # Write CSV
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Header
        header = ["train_track"] + test_tracks
        writer.writerow(header)
        
        # Rows
        for train_track in train_tracks:
            row = [train_track]
            for test_track in test_tracks:
                value = matrix.get((train_track, test_track), float("nan"))
                row.append(f"{value:.6f}" if not np.isnan(value) else "N/A")
            writer.writerow(row)
    
    print(f"[INFO] Pivot table saved: {output_path}")


def generate_cross_track_visualization(
    results: List[Dict],
    output_dir: Path,
    method_name: str,
    metrics: List[str] = ["R_rel_err"],
    splits: List[str] = ["test_iid"]
) -> None:
    """Generate cross-track performance degradation visualization."""
    if not HAS_VIS:
        print("[WARN] Matplotlib not available, skipping visualization")
        return
    
    for metric in metrics:
        for split in splits:
            # Extract data
            views = []
            values = []
            train_tracks = []
            test_tracks = []
            
            for result in results:
                view_name = result["view_name"]
                value = extract_metrics(result["eval_data"], metric, split, "mean")
                
                if value is not None and not np.isnan(value):
                    views.append(view_name)
                    values.append(value)
                    
                    if "2" in view_name:
                        train, test = view_name.split("2", 1)
                        train_tracks.append(train)
                        test_tracks.append(test)
                    else:
                        train_tracks.append("unknown")
                        test_tracks.append("unknown")
            
            if len(values) == 0:
                continue
            
            # Create bar chart
            fig, ax = plt.subplots(figsize=(10, 6))
            x_pos = np.arange(len(views))
            bars = ax.bar(x_pos, values, alpha=0.7)
            
            ax.set_xlabel("Cross-Track View", fontsize=12)
            ax.set_ylabel(f"{metric} (mean)", fontsize=12)
            ax.set_title(f"Cross-Track Performance: {method_name} ({split})", fontsize=14)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(views, rotation=45, ha="right")
            ax.grid(axis="y", alpha=0.3)
            
            # Add value labels on bars
            for i, (bar, val) in enumerate(zip(bars, values)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.4f}',
                       ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            chart_path = output_dir / f"cross_track_chart_{metric}_{split}.png"
            plt.savefig(chart_path, dpi=300, bbox_inches="tight")
            plt.close()
            
            print(f"[INFO] Chart saved: {chart_path}")


def generate_cross_track_report(
    results: List[Dict],
    output_dir: Path,
    method_name: str,
    metrics: List[str] = ["R_rel_err", "center_px_err"],
    splits: List[str] = ["test_iid"]
) -> None:
    """Generate comprehensive cross-track report."""
    report = {
        "method": method_name,
        "n_views": len(results),
        "views": [r["view_name"] for r in results],
        "cross_track_analysis": {},
    }
    
    for metric in metrics:
        report["cross_track_analysis"][metric] = {}
        for split in splits:
            view_data = {}
            for result in results:
                view_name = result["view_name"]
                mean_val = extract_metrics(result["eval_data"], metric, split, "mean")
                std_val = extract_metrics(result["eval_data"], metric, split, "std")
                
                view_data[view_name] = {
                    "mean": mean_val,
                    "std": std_val,
                }
            
            report["cross_track_analysis"][metric][split] = view_data
    
    # Save report
    report_path = output_dir / "cross_track_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n[INFO] Cross-track report saved: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-Track Protocol Evaluation and Reporting"
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        required=True,
        help="Dataset directory"
    )
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        help="Baseline method name"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for cross-track results"
    )
    parser.add_argument(
        "--views",
        type=str,
        nargs="+",
        default=None,
        help="Specific cross-track views to evaluate (default: all views in dataset/views/)"
    )
    parser.add_argument(
        "--track",
        type=str,
        default="image",
        help="Image track for predictions (default: image)"
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=["R_rel_err", "center_px_err"],
        help="Metrics to analyze (default: R_rel_err center_px_err)"
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["test_iid"],
        help="Splits to analyze (default: test_iid)"
    )
    
    args = parser.parse_args()
    
    print(f"[INFO] Cross-Track Evaluation for method: {args.method}")
    print(f"[INFO] Dataset: {args.dataset_dir}")
    
    # Find cross-track views
    views_dir = args.dataset_dir / "views"
    if not views_dir.exists():
        print(f"[ERROR] Views directory not found: {views_dir}")
        sys.exit(1)
    
    if args.views:
        view_names = args.views
    else:
        # Find all views
        view_names = [d.name for d in views_dir.iterdir() if d.is_dir()]
    
    if len(view_names) == 0:
        print("[ERROR] No cross-track views found")
        sys.exit(1)
    
    print(f"[INFO] Found {len(view_names)} cross-track views: {view_names}")
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Evaluate each view
    results = []
    for view_name in view_names:
        try:
            pred_dir = args.output_dir / f"predictions_{view_name}"
            eval_dir = args.output_dir / f"evaluation_{view_name}"
            
            result = evaluate_cross_track_view(
                args.dataset_dir,
                view_name,
                args.method,
                pred_dir,
                eval_dir,
                args.track
            )
            results.append(result)
            print(f"[{view_name}] Completed successfully")
        except Exception as e:
            print(f"[{view_name}] Failed: {e}")
            continue
    
    if len(results) == 0:
        print("[ERROR] No successful evaluations")
        sys.exit(1)
    
    # Generate reports
    print(f"\n[INFO] Generating cross-track reports...")
    
    # 1. CSV matrices
    print("  [1/3] Generating CSV matrices...")
    generate_cross_track_matrix(
        results,
        args.output_dir,
        args.method,
        args.metrics,
        args.splits
    )
    
    # 2. Visualizations
    print("  [2/3] Generating visualizations...")
    generate_cross_track_visualization(
        results,
        args.output_dir,
        args.method,
        args.metrics,
        args.splits
    )
    
    # 3. JSON report
    print("  [3/3] Generating JSON report...")
    generate_cross_track_report(
        results,
        args.output_dir,
        args.method,
        args.metrics,
        args.splits
    )
    
    print(f"\n[INFO] All cross-track reports saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

