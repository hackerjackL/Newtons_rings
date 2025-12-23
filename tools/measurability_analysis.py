#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Measurability Stratification Analysis Tool (Publication-Grade)

Comprehensive analysis tool for measurability stratification:
- Performance by measurability bins (good/medium/weak/unmeasurable)
- Failure case correlation with measurability
- Coherence-limited vs non-coherence failure diagnosis
- Visualizations (scatter plots, box plots, failure analysis)

Implements Benchmark requirement:
- "Must report measurability stratification (by_measurability_bin)"
- "Clearly state which failures come from coherence-limited vs non-coherence factors"

Design principles:
- Closed-loop: Full analysis pipeline with verification
- Robustness: Error handling, missing data handling
- Publication-grade: All outputs ready for papers

Usage:
    python tools/measurability_analysis.py \
        --eval_result results/eval_radial_fit.json \
        --per_sample_errors results/per_sample_errors_radial_fit_test_iid.jsonl \
        --dataset_dir out/vis512_v4_publication_mini \
        --output_dir results/measurability_analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.load_per_sample_errors import load_per_sample_errors

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_VIS = True
except ImportError:
    HAS_VIS = False


def _setup_publication_style():
    """Configure matplotlib for publication quality."""
    if HAS_VIS:
        plt.rcParams.update({
            'font.size': 10,
            'font.family': 'serif',
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1,
        })
        sns.set_style("whitegrid")


def load_measurability_data(
    eval_result_path: Path,
    per_sample_errors_path: Optional[Path] = None,
    dataset_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Load measurability data from evaluation results and per-sample errors.
    
    Returns:
        Dictionary with measurability data organized by split and bin
    """
    # Load evaluation result
    with eval_result_path.open("r", encoding="utf-8") as f:
        eval_data = json.load(f)
    
    # Load per-sample errors if available
    per_sample_errors = []
    if per_sample_errors_path and per_sample_errors_path.exists():
        per_sample_errors = load_per_sample_errors(per_sample_errors_path)
    
    # Load ground truth labels for measurability information
    measurability_map: Dict[int, Dict[str, Any]] = {}
    if dataset_dir:
        labels_dir = dataset_dir / "labels"
        for split in eval_data.get("splits", {}).keys():
            labels_path = labels_dir / f"{split}.jsonl"
            if labels_path.exists():
                with labels_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        sample = json.loads(line)
                        idx = sample.get("index")
                        if idx is not None:
                            fringe_gt = sample.get("fringe_gt", {})
                            meas = fringe_gt.get("measurability", {})
                            coherence = fringe_gt.get("coherence", {})
                            measurability_map[idx] = {
                                "bin": meas.get("bin", "unknown"),
                                "visibility_eff_p50": meas.get("visibility_eff", {}).get("p50"),
                                "coherence_length_um": coherence.get("length_um"),
                                "spectral_fwhm_nm": sample.get("sim_params", {}).get("light_spectrum_meta", {}).get("fwhm_nm"),
                                "visibility": sample.get("sim_params", {}).get("visibility"),
                                "photons_per_pixel": sample.get("sim_params", {}).get("photons_per_pixel"),
                                "read_noise_e": sample.get("sim_params", {}).get("read_noise_e"),
                                "blur_sigma_px": sample.get("sim_params", {}).get("blur_sigma_px"),
                            }
    
    # Organize data by split and measurability bin
    organized_data: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    
    for split_name, split_data in eval_data.get("splits", {}).items():
        organized_data[split_name] = {
            "good": [],
            "medium": [],
            "weak": [],
            "unmeasurable": [],
        }
        
        # Get by_measurability_bin data from evaluation
        by_bin = split_data.get("by_measurability_bin", {})
        
        # Add per-sample errors with measurability info
        for error_sample in per_sample_errors:
            if error_sample.get("split") == split_name:
                idx = error_sample.get("index")
                if idx in measurability_map:
                    meas_info = measurability_map[idx]
                    bin_name = meas_info["bin"]
                    if bin_name in organized_data[split_name]:
                        organized_data[split_name][bin_name].append({
                            "index": idx,
                            "R_rel_err": error_sample.get("R_rel_err"),
                            "center_px_err": error_sample.get("center_px_err"),
                            **meas_info
                        })
    
    return {
        "eval_data": eval_data,
        "organized_data": organized_data,
        "measurability_map": measurability_map,
    }


def analyze_measurability_stratification(
    data: Dict[str, Any],
    metrics: List[str] = ["R_rel_err", "center_px_err"]
) -> Dict[str, Any]:
    """
    Analyze performance by measurability bins.
    
    Returns:
        Dictionary with statistics for each bin
    """
    results: Dict[str, Any] = {}
    
    for split_name, split_data in data["organized_data"].items():
        results[split_name] = {}
        
        for bin_name in ["good", "medium", "weak", "unmeasurable"]:
            samples = split_data[bin_name]
            if not samples:
                continue
            
            bin_stats: Dict[str, Any] = {
                "n_samples": len(samples),
            }
            
            for metric in metrics:
                values = [s.get(metric) for s in samples if s.get(metric) is not None]
                if values:
                    values = np.array(values)
                    values = values[np.isfinite(values)]
                    if len(values) > 0:
                        bin_stats[metric] = {
                            "mean": float(np.mean(values)),
                            "std": float(np.std(values)),
                            "median": float(np.median(values)),
                            "p25": float(np.percentile(values, 25)),
                            "p75": float(np.percentile(values, 75)),
                            "min": float(np.min(values)),
                            "max": float(np.max(values)),
                        }
            
            results[split_name][bin_name] = bin_stats
    
    return results


def diagnose_failure_causes(
    data: Dict[str, Any],
    error_threshold: float = 0.1,
    metric: str = "R_rel_err"
) -> Dict[str, Any]:
    """
    Diagnose failure causes: coherence-limited vs non-coherence factors.
    
    Returns:
        Dictionary with failure diagnosis
    """
    diagnosis: Dict[str, Any] = {}
    
    for split_name, split_data in data["organized_data"].items():
        failures: List[Dict[str, Any]] = []
        coherence_limited = []
        non_coherence = []
        
        for bin_name in ["good", "medium", "weak", "unmeasurable"]:
            for sample in split_data[bin_name]:
                error = sample.get(metric)
                if error is not None and error > error_threshold:
                    failure_info = {
                        "index": sample["index"],
                        "bin": bin_name,
                        "error": error,
                        "visibility_eff_p50": sample.get("visibility_eff_p50"),
                        "coherence_length_um": sample.get("coherence_length_um"),
                        "spectral_fwhm_nm": sample.get("spectral_fwhm_nm"),
                        "visibility": sample.get("visibility"),
                        "photons_per_pixel": sample.get("photons_per_pixel"),
                        "read_noise_e": sample.get("read_noise_e"),
                        "blur_sigma_px": sample.get("blur_sigma_px"),
                    }
                    failures.append(failure_info)
                    
                    # Classify failure cause
                    # Coherence-limited: low coherence length or high spectral bandwidth
                    is_coherence_limited = False
                    if sample.get("coherence_length_um") is not None:
                        if sample["coherence_length_um"] < 10.0:  # Low coherence
                            is_coherence_limited = True
                    if sample.get("spectral_fwhm_nm") is not None:
                        if sample["spectral_fwhm_nm"] > 20.0:  # High bandwidth
                            is_coherence_limited = True
                    
                    if is_coherence_limited:
                        coherence_limited.append(failure_info)
                    else:
                        # Non-coherence: low visibility, high noise, high blur
                        non_coherence.append(failure_info)
        
        diagnosis[split_name] = {
            "total_failures": len(failures),
            "coherence_limited": {
                "count": len(coherence_limited),
                "percentage": 100.0 * len(coherence_limited) / len(failures) if failures else 0.0,
                "samples": coherence_limited[:10],  # Top 10 examples
            },
            "non_coherence": {
                "count": len(non_coherence),
                "percentage": 100.0 * len(non_coherence) / len(failures) if failures else 0.0,
                "samples": non_coherence[:10],  # Top 10 examples
            },
            "by_bin": {
                bin_name: len([f for f in failures if f["bin"] == bin_name])
                for bin_name in ["good", "medium", "weak", "unmeasurable"]
            },
        }
    
    return diagnosis


def generate_visualizations(
    data: Dict[str, Any],
    analysis_results: Dict[str, Any],
    diagnosis: Dict[str, Any],
    output_dir: Path,
    metrics: List[str] = ["R_rel_err", "center_px_err"]
) -> None:
    """Generate visualization plots."""
    if not HAS_VIS:
        print("[WARN] Matplotlib not available. Skipping visualizations.")
        return
    
    _setup_publication_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Performance by measurability bin (box plot)
    for metric in metrics:
        fig, axes = plt.subplots(1, len(data["organized_data"]), figsize=(6 * len(data["organized_data"]), 6))
        if len(data["organized_data"]) == 1:
            axes = [axes]
        
        for ax_idx, (split_name, split_data) in enumerate(data["organized_data"].items()):
            ax = axes[ax_idx]
            
            plot_data = []
            labels = []
            for bin_name in ["good", "medium", "weak", "unmeasurable"]:
                samples = split_data[bin_name]
                values = [s.get(metric) for s in samples if s.get(metric) is not None]
                values = [v for v in values if np.isfinite(v)]
                if values:
                    plot_data.append(values)
                    labels.append(bin_name.title())
            
            if plot_data:
                bp = ax.boxplot(plot_data, labels=labels, patch_artist=True)
                for patch in bp['boxes']:
                    patch.set_facecolor('lightblue')
                    patch.set_alpha(0.7)
                
                ax.set_ylabel(metric.replace("_", " ").title(), fontweight="bold")
                ax.set_title(f"{split_name} - Performance by Measurability", fontweight="bold")
                ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plot_path = output_dir / f"measurability_boxplot_{metric}.png"
        plt.savefig(plot_path)
        plt.close()
        print(f"  [OK] Generated box plot: {plot_path.name}")
    
    # 2. Scatter plot: measurability vs performance
    for metric in metrics:
        fig, axes = plt.subplots(1, len(data["organized_data"]), figsize=(6 * len(data["organized_data"]), 6))
        if len(data["organized_data"]) == 1:
            axes = [axes]
        
        for ax_idx, (split_name, split_data) in enumerate(data["organized_data"].items()):
            ax = axes[ax_idx]
            
            colors = {"good": "green", "medium": "yellow", "weak": "orange", "unmeasurable": "red"}
            for bin_name in ["good", "medium", "weak", "unmeasurable"]:
                samples = split_data[bin_name]
                vis_eff = [s.get("visibility_eff_p50") for s in samples]
                errors = [s.get(metric) for s in samples]
                
                # Filter valid pairs
                valid_pairs = [(v, e) for v, e in zip(vis_eff, errors) 
                              if v is not None and e is not None and np.isfinite(v) and np.isfinite(e)]
                if valid_pairs:
                    vis_eff_vals, error_vals = zip(*valid_pairs)
                    ax.scatter(vis_eff_vals, error_vals, label=bin_name.title(), 
                             color=colors.get(bin_name, "gray"), alpha=0.6, s=20)
            
            ax.set_xlabel("Visibility Effective (p50)", fontweight="bold")
            ax.set_ylabel(metric.replace("_", " ").title(), fontweight="bold")
            ax.set_title(f"{split_name} - Measurability vs Performance", fontweight="bold")
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = output_dir / f"measurability_scatter_{metric}.png"
        plt.savefig(plot_path)
        plt.close()
        print(f"  [OK] Generated scatter plot: {plot_path.name}")
    
    # 3. Failure cause diagnosis (bar chart)
    for split_name, diag_data in diagnosis.items():
        fig, ax = plt.subplots(figsize=(8, 6))
        
        causes = ["Coherence-Limited", "Non-Coherence"]
        counts = [
            diag_data["coherence_limited"]["count"],
            diag_data["non_coherence"]["count"]
        ]
        
        bars = ax.bar(causes, counts, color=['red', 'blue'], alpha=0.7, edgecolor='black')
        ax.set_ylabel("Number of Failures", fontweight="bold")
        ax.set_title(f"{split_name} - Failure Cause Diagnosis", fontweight="bold")
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add percentage labels
        total = sum(counts)
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            percentage = 100.0 * count / total if total > 0 else 0.0
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{count}\n({percentage:.1f}%)',
                   ha='center', va='bottom', fontweight="bold")
        
        plt.tight_layout()
        plot_path = output_dir / f"failure_diagnosis_{split_name}.png"
        plt.savefig(plot_path)
        plt.close()
        print(f"  [OK] Generated diagnosis chart: {plot_path.name}")


def generate_reports(
    analysis_results: Dict[str, Any],
    diagnosis: Dict[str, Any],
    output_dir: Path
) -> None:
    """Generate CSV and JSON reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # CSV: Performance by measurability bin
    csv_rows = []
    for split_name, split_results in analysis_results.items():
        for bin_name, bin_stats in split_results.items():
            row = {
                "Split": split_name,
                "MeasurabilityBin": bin_name,
                "NSamples": bin_stats.get("n_samples", 0),
            }
            
            for metric in ["R_rel_err", "center_px_err"]:
                if metric in bin_stats:
                    metric_stats = bin_stats[metric]
                    row[f"{metric}_mean"] = metric_stats.get("mean")
                    row[f"{metric}_std"] = metric_stats.get("std")
                    row[f"{metric}_median"] = metric_stats.get("median")
                    row[f"{metric}_p25"] = metric_stats.get("p25")
                    row[f"{metric}_p75"] = metric_stats.get("p75")
            
            csv_rows.append(row)
    
    if csv_rows:
        df = pd.DataFrame(csv_rows)
        csv_path = output_dir / "measurability_stratification.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"  [OK] Generated CSV: {csv_path}")
    
    # JSON: Full analysis results
    json_data = {
        "analysis_results": analysis_results,
        "diagnosis": diagnosis,
    }
    
    json_path = output_dir / "measurability_analysis.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"  [OK] Generated JSON: {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measurability Stratification Analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--eval_result",
        type=Path,
        required=True,
        help="Evaluation result JSON file"
    )
    parser.add_argument(
        "--per_sample_errors",
        type=Path,
        default=None,
        help="Per-sample errors JSONL file (optional, for detailed analysis)"
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=None,
        help="Dataset directory (for loading measurability info from labels)"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for all results"
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=["R_rel_err", "center_px_err"],
        help="Metrics to analyze"
    )
    parser.add_argument(
        "--error_threshold",
        type=float,
        default=0.1,
        help="Error threshold for failure classification"
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Measurability Stratification Analysis")
    print("=" * 80)
    print(f"Evaluation result: {args.eval_result}")
    print(f"Output directory: {args.output_dir}")
    print()
    
    # Load data
    print("[1/4] Loading data...")
    try:
        data = load_measurability_data(
            eval_result_path=args.eval_result,
            per_sample_errors_path=args.per_sample_errors,
            dataset_dir=args.dataset_dir
        )
        print("[OK] Data loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load data: {e}")
        sys.exit(1)
    
    # Analyze stratification
    print("[2/4] Analyzing measurability stratification...")
    try:
        analysis_results = analyze_measurability_stratification(data, args.metrics)
        print("[OK] Analysis completed")
    except Exception as e:
        print(f"[ERROR] Analysis failed: {e}")
        sys.exit(1)
    
    # Diagnose failure causes
    print("[3/4] Diagnosing failure causes...")
    try:
        diagnosis = diagnose_failure_causes(data, args.error_threshold, args.metrics[0])
        print("[OK] Diagnosis completed")
    except Exception as e:
        print(f"[ERROR] Diagnosis failed: {e}")
        sys.exit(1)
    
    # Generate reports and visualizations
    print("[4/4] Generating reports and visualizations...")
    try:
        generate_reports(analysis_results, diagnosis, args.output_dir)
        generate_visualizations(data, analysis_results, diagnosis, args.output_dir, args.metrics)
        print("[OK] Reports generated")
    except Exception as e:
        print(f"[ERROR] Report generation failed: {e}")
        sys.exit(1)
    
    print()
    print("=" * 80)
    print(f"[DONE] Measurability analysis completed")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()

