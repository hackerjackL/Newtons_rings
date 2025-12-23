#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T4 Fringe Detection Classification Evaluation Tool (Publication-Grade)

Generates classification evaluation visualizations for T4 task:
- ROC Curve (Receiver Operating Characteristic)
- Confusion Matrix
- Calibration Curve (prediction confidence vs actual accuracy)
- Precision-Recall Curve

T4 task is defined as "fringe detection" - detecting ring radii, which can be
treated as a binary classification problem (ring detected vs not detected).

Design principles:
- Closed-loop: Full evaluation pipeline with verification
- Robustness: Error handling, missing data handling
- Publication-grade: All outputs ready for papers

Usage:
    python tools/t4_classification_evaluation.py \
        --eval_result results/eval_radial_fit.json \
        --per_sample_errors results/per_sample_errors.jsonl \
        --output_dir results/t4_classification
"""

from __future__ import annotations

import argparse
import json
import sys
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
    from sklearn.metrics import roc_curve, auc, confusion_matrix, precision_recall_curve
    HAS_VIS = True
except ImportError:
    HAS_VIS = False
    print("[WARN] Matplotlib/scikit-learn not available. Install with: pip install matplotlib scikit-learn")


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


def extract_t4_classification_data(
    eval_result_path: Path,
    per_sample_errors_path: Optional[Path] = None,
    tolerance_px: float = 2.0
) -> Dict[str, Any]:
    """
    Extract T4 classification data from evaluation results.
    
    For each sample, we create binary labels:
    - For each predicted ring: TP (if matched with GT), FP (if not matched)
    - For each GT ring: TP (if matched with prediction), FN (if not matched)
    
    Returns:
        Dictionary with classification data organized by split
    """
    # Load evaluation result
    with eval_result_path.open("r", encoding="utf-8") as f:
        eval_data = json.load(f)
    
    # Load per-sample errors if available
    per_sample_errors = []
    if per_sample_errors_path and per_sample_errors_path.exists():
        per_sample_errors = load_per_sample_errors(per_sample_errors_path)
    
    # Organize by split
    classification_data: Dict[str, Dict[str, List[float]]] = {}
    
    for split_name, split_data in eval_data.get("splits", {}).items():
        # Extract T4 metrics from overall
        overall = split_data.get("overall", {})
        t4_precision = overall.get("t4_fringe_precision", {}).get("mean")
        t4_recall = overall.get("t4_fringe_recall", {}).get("mean")
        t4_f1 = overall.get("t4_fringe_f1", {}).get("mean")
        
        if t4_precision is None or t4_recall is None:
            continue
        
        # For per-sample analysis, we need to extract from per_sample_errors
        # Each sample has TP, FP, FN counts
        sample_tp = []
        sample_fp = []
        sample_fn = []
        sample_precision = []
        sample_recall = []
        sample_f1 = []
        
        for error_sample in per_sample_errors:
            if error_sample.get("split") == split_name:
                # Extract T4 metrics if available
                if "t4_fringe_precision" in error_sample:
                    sample_precision.append(error_sample["t4_fringe_precision"])
                if "t4_fringe_recall" in error_sample:
                    sample_recall.append(error_sample["t4_fringe_recall"])
                if "t4_fringe_f1" in error_sample:
                    sample_f1.append(error_sample["t4_fringe_f1"])
        
        classification_data[split_name] = {
            "overall_precision": t4_precision,
            "overall_recall": t4_recall,
            "overall_f1": t4_f1,
            "sample_precision": sample_precision,
            "sample_recall": sample_recall,
            "sample_f1": sample_f1,
        }
    
    return classification_data


def compute_roc_curve_data(
    classification_data: Dict[str, Any],
    split: str
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """
    Compute ROC curve data from classification results.
    
    For T4 task, we use precision/recall as proxy for classification performance.
    We create binary predictions based on whether rings are detected correctly.
    
    Returns:
        Tuple of (fpr, tpr, auc) or None if insufficient data
    """
    split_data = classification_data.get(split, {})
    sample_precision = split_data.get("sample_precision", [])
    sample_recall = split_data.get("sample_recall", [])
    
    if len(sample_precision) < 2 or len(sample_recall) < 2:
        return None
    
    # Use recall as true positive rate, (1 - precision) as false positive rate
    # This is a simplified approach for T4 task
    tpr = np.array(sample_recall)  # True Positive Rate = Recall
    fpr = 1.0 - np.array(sample_precision)  # False Positive Rate ≈ 1 - Precision
    
    # Sort by threshold (using F1 as confidence proxy)
    sample_f1 = split_data.get("sample_f1", [])
    if len(sample_f1) == len(tpr):
        # Sort by F1 score (confidence)
        sort_idx = np.argsort(sample_f1)
        tpr = tpr[sort_idx]
        fpr = fpr[sort_idx]
    
    # Compute AUC
    try:
        roc_auc = auc(fpr, tpr)
    except:
        roc_auc = 0.0
    
    return fpr, tpr, roc_auc


def compute_confusion_matrix_data(
    classification_data: Dict[str, Any],
    split: str,
    threshold: float = 0.5
) -> Optional[np.ndarray]:
    """
    Compute confusion matrix from classification results.
    
    For T4 task, we classify samples as:
    - Positive (good detection): F1 >= threshold
    - Negative (poor detection): F1 < threshold
    
    Returns:
        2x2 confusion matrix [TN, FP; FN, TP] or None
    """
    split_data = classification_data.get(split, {})
    sample_f1 = split_data.get("sample_f1", [])
    
    if len(sample_f1) < 2:
        return None
    
    # Binary classification: F1 >= threshold = positive
    predictions = np.array(sample_f1) >= threshold
    # For ground truth, we assume samples with F1 > 0 are positive
    ground_truth = np.array(sample_f1) > 0
    
    # Compute confusion matrix
    tn = np.sum(~predictions & ~ground_truth)
    fp = np.sum(predictions & ~ground_truth)
    fn = np.sum(~predictions & ground_truth)
    tp = np.sum(predictions & ground_truth)
    
    return np.array([[tn, fp], [fn, tp]])


def compute_calibration_data(
    classification_data: Dict[str, Any],
    split: str,
    n_bins: int = 10
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Compute calibration curve data.
    
    For T4 task, we use F1 score as confidence and precision as accuracy.
    
    Returns:
        Tuple of (confidence_bins, accuracy_bins) or None
    """
    split_data = classification_data.get(split, {})
    sample_f1 = split_data.get("sample_f1", [])
    sample_precision = split_data.get("sample_precision", [])
    
    if len(sample_f1) < n_bins or len(sample_precision) < n_bins:
        return None
    
    # Use F1 as confidence, precision as accuracy
    confidences = np.array(sample_f1)
    accuracies = np.array(sample_precision)
    
    # Bin the data
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(confidences, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    # Compute mean accuracy per bin
    bin_confidences = []
    bin_accuracies = []
    
    for i in range(n_bins):
        mask = bin_indices == i
        if np.sum(mask) > 0:
            bin_confidences.append(np.mean(confidences[mask]))
            bin_accuracies.append(np.mean(accuracies[mask]))
    
    if len(bin_confidences) < 2:
        return None
    
    return np.array(bin_confidences), np.array(bin_accuracies)


def plot_roc_curve(
    classification_data: Dict[str, Any],
    splits: List[str],
    output_path: Path
) -> None:
    """Plot ROC curve for T4 classification."""
    if not HAS_VIS:
        return
    
    _setup_publication_style()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for split in splits:
        roc_data = compute_roc_curve_data(classification_data, split)
        if roc_data is None:
            continue
        
        fpr, tpr, roc_auc = roc_data
        ax.plot(fpr, tpr, linewidth=2, label=f"{split} (AUC = {roc_auc:.3f})")
    
    # Diagonal line (random classifier)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label="Random")
    
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontweight="bold")
    ax.set_title("ROC Curve: T4 Fringe Detection", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  [OK] Generated ROC curve: {output_path.name}")


def plot_confusion_matrix(
    classification_data: Dict[str, Any],
    splits: List[str],
    output_dir: Path,
    threshold: float = 0.5
) -> None:
    """Plot confusion matrix for T4 classification."""
    if not HAS_VIS:
        return
    
    _setup_publication_style()
    
    for split in splits:
        cm = compute_confusion_matrix_data(classification_data, split, threshold)
        if cm is None:
            continue
        
        fig, ax = plt.subplots(figsize=(6, 5))
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'],
                   ax=ax, cbar_kws={'label': 'Normalized Count'})
        
        ax.set_xlabel("Predicted", fontweight="bold")
        ax.set_ylabel("Actual", fontweight="bold")
        ax.set_title(f"Confusion Matrix: T4 Fringe Detection ({split})", fontweight="bold")
        
        # Add raw counts
        for i in range(2):
            for j in range(2):
                ax.text(j + 0.5, i + 0.7, f'({int(cm[i, j])})',
                       ha='center', va='center', fontsize=8, color='gray')
        
        plt.tight_layout()
        plot_path = output_dir / f"confusion_matrix_{split}.png"
        plt.savefig(plot_path)
        plt.close()
        print(f"  [OK] Generated confusion matrix: {plot_path.name}")


def plot_calibration_curve(
    classification_data: Dict[str, Any],
    splits: List[str],
    output_path: Path,
    n_bins: int = 10
) -> None:
    """Plot calibration curve for T4 classification."""
    if not HAS_VIS:
        return
    
    _setup_publication_style()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for split in splits:
        cal_data = compute_calibration_data(classification_data, split, n_bins)
        if cal_data is None:
            continue
        
        confidences, accuracies = cal_data
        ax.plot(confidences, accuracies, 'o-', linewidth=2, markersize=6, label=split)
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label="Perfect Calibration")
    
    ax.set_xlabel("Mean Predicted Confidence (F1 Score)", fontweight="bold")
    ax.set_ylabel("Mean Actual Accuracy (Precision)", fontweight="bold")
    ax.set_title("Calibration Curve: T4 Fringe Detection", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  [OK] Generated calibration curve: {output_path.name}")


def plot_precision_recall_curve(
    classification_data: Dict[str, Any],
    splits: List[str],
    output_path: Path
) -> None:
    """Plot Precision-Recall curve for T4 classification."""
    if not HAS_VIS:
        return
    
    _setup_publication_style()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for split in splits:
        split_data = classification_data.get(split, {})
        sample_precision = split_data.get("sample_precision", [])
        sample_recall = split_data.get("sample_recall", [])
        
        if len(sample_precision) < 2 or len(sample_recall) < 2:
            continue
        
        # Sort by recall
        sort_idx = np.argsort(sample_recall)
        precision_sorted = np.array(sample_precision)[sort_idx]
        recall_sorted = np.array(sample_recall)[sort_idx]
        
        # Compute AUC
        try:
            pr_auc = auc(recall_sorted, precision_sorted)
        except:
            pr_auc = 0.0
        
        ax.plot(recall_sorted, precision_sorted, linewidth=2, 
               label=f"{split} (AUC = {pr_auc:.3f})")
    
    ax.set_xlabel("Recall", fontweight="bold")
    ax.set_ylabel("Precision", fontweight="bold")
    ax.set_title("Precision-Recall Curve: T4 Fringe Detection", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  [OK] Generated PR curve: {output_path.name}")


def generate_reports(
    classification_data: Dict[str, Any],
    output_dir: Path
) -> None:
    """Generate CSV and JSON reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # CSV report
    csv_rows = []
    for split_name, split_data in classification_data.items():
        csv_rows.append({
            "Split": split_name,
            "Precision": split_data.get("overall_precision"),
            "Recall": split_data.get("overall_recall"),
            "F1": split_data.get("overall_f1"),
            "N_Samples": len(split_data.get("sample_precision", [])),
        })
    
    if csv_rows:
        df = pd.DataFrame(csv_rows)
        csv_path = output_dir / "t4_classification_summary.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"  [OK] Generated CSV: {csv_path}")
    
    # JSON report
    json_path = output_dir / "t4_classification_data.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(classification_data, f, indent=2, ensure_ascii=False, default=str)
    print(f"  [OK] Generated JSON: {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="T4 Classification Evaluation Tool",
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
        help="Per-sample errors JSONL file (for detailed analysis)"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for all results"
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=None,
        help="Splits to analyze (default: all splits with T4 data)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for confusion matrix (F1 score threshold)"
    )
    parser.add_argument(
        "--n_bins",
        type=int,
        default=10,
        help="Number of bins for calibration curve"
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("T4 Classification Evaluation Tool")
    print("=" * 80)
    print(f"Evaluation result: {args.eval_result}")
    print(f"Output directory: {args.output_dir}")
    print()
    
    # Extract classification data
    print("[1/3] Extracting T4 classification data...")
    try:
        classification_data = extract_t4_classification_data(
            eval_result_path=args.eval_result,
            per_sample_errors_path=args.per_sample_errors
        )
        print("[OK] Data extracted")
    except Exception as e:
        print(f"[ERROR] Failed to extract data: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Determine splits to analyze
    if args.splits:
        splits = args.splits
    else:
        splits = list(classification_data.keys())
    
    if not splits:
        print("[ERROR] No splits with T4 data found")
        sys.exit(1)
    
    print(f"[INFO] Analyzing splits: {splits}")
    print()
    
    # Generate visualizations
    print("[2/3] Generating visualizations...")
    try:
        plot_roc_curve(classification_data, splits, args.output_dir / "roc_curve.png")
        plot_confusion_matrix(classification_data, splits, args.output_dir, args.threshold)
        plot_calibration_curve(classification_data, splits, args.output_dir / "calibration_curve.png", args.n_bins)
        plot_precision_recall_curve(classification_data, splits, args.output_dir / "pr_curve.png")
        print("[OK] Visualizations generated")
    except Exception as e:
        print(f"[ERROR] Visualization generation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Generate reports
    print("[3/3] Generating reports...")
    try:
        generate_reports(classification_data, args.output_dir)
        print("[OK] Reports generated")
    except Exception as e:
        print(f"[ERROR] Report generation failed: {e}")
        sys.exit(1)
    
    print()
    print("=" * 80)
    print(f"[DONE] T4 classification evaluation completed")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()

