#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
K-Fold Cross-Validation Automation Script (Publication-Grade)

Automates the complete K-fold cross-validation pipeline:
1. Generate K-fold splits
2. Run training and evaluation for each fold
3. Aggregate results across folds (mean, std, CI)
4. Generate comprehensive reports

Design principles:
- Closed-loop: Full automation with verification
- Robustness: Error handling, resume capability
- Publication-grade: All outputs ready for papers

Usage:
    python tools/kfold_automation.py \
        --method resnet18 \
        --dataset_dir out/vis512_v4_publication_mini \
        --k 5 \
        --output_dir runs/kfold_cv \
        --track srgb
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.experiment_design import k_fold_cross_validation
from tools.statistical_analysis import bootstrap_confidence_interval


def create_fold_labels(
    dataset_dir: Path,
    fold_idx: int,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    output_dir: Path,
    split_name: str = "train"
) -> Tuple[Path, Path]:
    """
    Create train/val label files for a specific fold.
    
    Args:
        dataset_dir: Dataset directory
        fold_idx: Fold index (0-based)
        train_indices: Training sample indices
        val_indices: Validation sample indices
        output_dir: Output directory for fold labels
        split_name: Source split name (e.g., "train")
    
    Returns:
        Tuple of (train_labels_path, val_labels_path)
    """
    labels_dir = dataset_dir / "labels"
    source_labels_path = labels_dir / f"{split_name}.jsonl"
    
    if not source_labels_path.exists():
        raise FileNotFoundError(f"Source labels not found: {source_labels_path}")
    
    # Load all samples
    all_samples = []
    with source_labels_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_samples.append(json.loads(line))
    
    # Create fold labels directory
    fold_labels_dir = output_dir / f"fold_{fold_idx}" / "labels"
    fold_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract train and val samples
    train_samples = [all_samples[i] for i in train_indices if i < len(all_samples)]
    val_samples = [all_samples[i] for i in val_indices if i < len(all_samples)]
    
    # Write train labels
    train_labels_path = fold_labels_dir / "train.jsonl"
    with train_labels_path.open("w", encoding="utf-8") as f:
        for sample in train_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    
    # Write val labels
    val_labels_path = fold_labels_dir / "val.jsonl"
    with val_labels_path.open("w", encoding="utf-8") as f:
        for sample in val_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    
    return train_labels_path, val_labels_path


def run_experiment_for_fold(
    method_name: str,
    dataset_dir: Path,
    fold_idx: int,
    fold_labels_dir: Path,
    output_dir: Path,
    track: str = "srgb",
    global_seed: int = 42,
    dl_model_path: Optional[Path] = None,
    ml_model_path: Optional[Path] = None,
    pinn_model_path: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Run training and evaluation for a specific fold.
    
    Returns:
        Dictionary with paths to predictions and evaluation results
    """
    fold_output_dir = output_dir / f"fold_{fold_idx}"
    fold_output_dir.mkdir(parents=True, exist_ok=True)
    
    pred_dir = fold_output_dir / "preds"
    eval_output_file = fold_output_dir / "eval_report.json"
    per_sample_errors_file = fold_output_dir / "per_sample_errors.jsonl"
    
    # Check if already completed
    if eval_output_file.exists() and per_sample_errors_file.exists():
        print(f"  [SKIP] Fold {fold_idx} already completed")
        return {
            "pred_dir": pred_dir,
            "eval_report": eval_output_file,
            "per_sample_errors": per_sample_errors_file,
        }
    
    train_labels_path = fold_labels_dir / "train.jsonl"
    val_labels_path = fold_labels_dir / "val.jsonl"
    
    # For deep learning methods, need to train first
    if method_name.startswith(("resnet", "efficientnet", "vit", "convnext", "regnet", 
                                "mobilenet", "densenet", "swin", "resnext", "customcnn")):
        if dl_model_path is None:
            train_output_dir = fold_output_dir / "model"
            train_cmd = [
                sys.executable, str(ROOT / "baselines" / "train_dl_baseline.py"),
                "--model_name", method_name,
                "--train_labels", str(train_labels_path),
                "--val_labels", str(val_labels_path),
                "--dataset_dir", str(dataset_dir),
                "--track", track,
                "--save_dir", str(train_output_dir),
                "--global_seed", str(global_seed),
            ]
            print(f"  [TRAIN] Training {method_name} for fold {fold_idx}...")
            train_result = subprocess.run(train_cmd, capture_output=True, text=True, cwd=ROOT)
            if train_result.returncode != 0:
                raise RuntimeError(f"Training failed for fold {fold_idx}: {train_result.stderr}")
            dl_model_path = train_output_dir
    
    # For ML methods, need to train first
    elif method_name in ("randomforest", "svr", "xgboost", "gradientboosting", "ridge"):
        if ml_model_path is None:
            train_output_dir = fold_output_dir / "model"
            train_cmd = [
                sys.executable, str(ROOT / "baselines" / "train_ml_baseline.py"),
                "--model_type", method_name,
                "--train_labels", str(train_labels_path),
                "--val_labels", str(val_labels_path),
                "--dataset_dir", str(dataset_dir),
                "--track", track,
                "--save_dir", str(train_output_dir),
                "--global_seed", str(global_seed),
            ]
            print(f"  [TRAIN] Training {method_name} for fold {fold_idx}...")
            train_result = subprocess.run(train_cmd, capture_output=True, text=True, cwd=ROOT)
            if train_result.returncode != 0:
                raise RuntimeError(f"Training failed for fold {fold_idx}: {train_result.stderr}")
            ml_model_path = train_output_dir
    
    # For PINN methods, need to train first
    elif method_name.startswith(("standardpinn", "hardconstraintpinn", "physicsinformed",
                                  "fourierpinn", "radialawarepinn", "multiscalepinn",
                                  "attentionpinn", "hybridpinn")):
        if pinn_model_path is None:
            train_output_dir = fold_output_dir / "model"
            variant = method_name.replace("pinn", "").replace("standard", "standard")
            train_cmd = [
                sys.executable, str(ROOT / "baselines" / "train_pinn_baseline.py"),
                "--model_name", "pinn",
                "--variant", variant,
                "--train_labels", str(train_labels_path),
                "--val_labels", str(val_labels_path),
                "--dataset_dir", str(dataset_dir),
                "--track", track,
                "--save_dir", str(train_output_dir),
                "--global_seed", str(global_seed),
            ]
            print(f"  [TRAIN] Training {method_name} for fold {fold_idx}...")
            train_result = subprocess.run(train_cmd, capture_output=True, text=True, cwd=ROOT)
            if train_result.returncode != 0:
                raise RuntimeError(f"Training failed for fold {fold_idx}: {train_result.stderr}")
            pinn_model_path = train_output_dir
    
    # Run predictions on validation set
    run_probes_cmd = [
        sys.executable, str(ROOT / "tools" / "run_probes.py"),
        "--dataset_dir", str(dataset_dir),
        "--labels_dir", str(fold_labels_dir),
        "--methods", method_name,
        "--track", track,
        "--out_dir", str(pred_dir),
        "--splits", "val",  # Only evaluate on validation set
        "--global_seed", str(global_seed),
    ]
    if dl_model_path:
        run_probes_cmd.extend(["--dl_model_path", str(dl_model_path)])
    if ml_model_path:
        run_probes_cmd.extend(["--ml_model_path", str(ml_model_path)])
    if pinn_model_path:
        run_probes_cmd.extend(["--pinn_model_path", str(pinn_model_path)])
    
    print(f"  [PREDICT] Running predictions for fold {fold_idx}...")
    pred_result = subprocess.run(run_probes_cmd, capture_output=True, text=True, cwd=ROOT)
    if pred_result.returncode != 0:
        raise RuntimeError(f"Prediction failed for fold {fold_idx}: {pred_result.stderr}")
    
    # Run evaluation
    evaluate_cmd = [
        sys.executable, str(ROOT / "benchmark" / "evaluate.py"),
        "--dataset_dir", str(dataset_dir),
        "--labels_dir", str(fold_labels_dir),
        "--pred_dir", str(pred_dir),
        "--output", str(eval_output_file),
        "--save_per_sample_errors", str(per_sample_errors_file),
        "--splits", "val",
    ]
    
    print(f"  [EVALUATE] Evaluating fold {fold_idx}...")
    eval_result = subprocess.run(evaluate_cmd, capture_output=True, text=True, cwd=ROOT)
    if eval_result.returncode != 0:
        raise RuntimeError(f"Evaluation failed for fold {fold_idx}: {eval_result.stderr}")
    
    return {
        "pred_dir": pred_dir,
        "eval_report": eval_output_file,
        "per_sample_errors": per_sample_errors_file,
    }


def aggregate_kfold_results(
    eval_reports: List[Path],
    output_dir: Path,
    method_name: str,
    metrics: List[str] = ["R_rel_err", "center_px_err"],
    split: str = "val"
) -> Dict[str, Any]:
    """
    Aggregate results across K folds.
    
    Returns:
        Dictionary with aggregated statistics
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load all fold results
    fold_results: Dict[str, Dict[int, float]] = {}
    for metric in metrics:
        fold_results[metric] = {}
    
    for fold_idx, eval_report in enumerate(eval_reports):
        if not eval_report.exists():
            print(f"  [WARN] Evaluation report not found for fold {fold_idx}: {eval_report}")
            continue
        
        try:
            with eval_report.open("r", encoding="utf-8") as f:
                eval_data = json.load(f)
            
            split_data = eval_data.get("splits", {}).get(split, {})
            overall_data = split_data.get("overall", {})
            
            for metric in metrics:
                metric_value = overall_data.get(metric, {}).get("mean")
                if metric_value is not None:
                    fold_results[metric][fold_idx] = metric_value
        except Exception as e:
            print(f"  [ERROR] Failed to load fold {fold_idx} results: {e}")
            continue
    
    # Aggregate statistics
    aggregated: Dict[str, Any] = {
        "method": method_name,
        "k": len(eval_reports),
        "split": split,
        "metrics": {},
    }
    
    for metric in metrics:
        values = list(fold_results[metric].values())
        if not values:
            continue
        
        values = np.array(values)
        values = values[np.isfinite(values)]
        
        if len(values) == 0:
            continue
        
        # Basic statistics
        mean_val = float(np.mean(values))
        std_val = float(np.std(values))
        median_val = float(np.median(values))
        min_val = float(np.min(values))
        max_val = float(np.max(values))
        
        # Bootstrap CI
        ci = bootstrap_confidence_interval(values, confidence=0.95, n_bootstrap=10000)
        
        aggregated["metrics"][metric] = {
            "mean": mean_val,
            "std": std_val,
            "median": median_val,
            "min": min_val,
            "max": max_val,
            "bootstrap_ci": {
                "mean": ci.mean,
                "lower": ci.lower,
                "upper": ci.upper,
                "confidence": ci.confidence,
            },
            "fold_values": {str(k): float(v) for k, v in fold_results[metric].items()},
        }
    
    # Save aggregated results
    json_path = output_dir / "kfold_aggregated_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(aggregated, f, indent=2, ensure_ascii=False)
    print(f"  [OK] Generated aggregated results: {json_path}")
    
    # Generate CSV
    csv_rows = []
    for metric, metric_data in aggregated["metrics"].items():
        csv_rows.append({
            "Method": method_name,
            "Metric": metric,
            "Split": split,
            "K": aggregated["k"],
            "Mean": metric_data["mean"],
            "Std": metric_data["std"],
            "Median": metric_data["median"],
            "Min": metric_data["min"],
            "Max": metric_data["max"],
            "CI_Lower": metric_data["bootstrap_ci"]["lower"],
            "CI_Upper": metric_data["bootstrap_ci"]["upper"],
        })
    
    if csv_rows:
        df = pd.DataFrame(csv_rows)
        csv_path = output_dir / "kfold_aggregated_results.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"  [OK] Generated CSV: {csv_path}")
    
    return aggregated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="K-Fold Cross-Validation Automation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        help="Baseline method name"
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        required=True,
        help="Dataset directory"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of folds"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for all results"
    )
    parser.add_argument(
        "--track",
        type=str,
        default="srgb",
        choices=["srgb", "raw", "image"],
        help="Image track to use"
    )
    parser.add_argument(
        "--split_name",
        type=str,
        default="train",
        help="Source split name to use for K-fold CV"
    )
    parser.add_argument(
        "--global_seed",
        type=int,
        default=42,
        help="Global random seed for reproducibility"
    )
    parser.add_argument(
        "--cv_seed",
        type=int,
        default=42,
        help="Random seed for K-fold split generation"
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=["R_rel_err", "center_px_err"],
        help="Metrics to analyze"
    )
    parser.add_argument(
        "--dl_model_path",
        type=Path,
        default=None,
        help="Path to pre-trained DL model directory (optional)"
    )
    parser.add_argument(
        "--ml_model_path",
        type=Path,
        default=None,
        help="Path to pre-trained ML model directory (optional)"
    )
    parser.add_argument(
        "--pinn_model_path",
        type=Path,
        default=None,
        help="Path to pre-trained PINN model directory (optional)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing results (skip completed folds)"
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("K-Fold Cross-Validation Automation")
    print("=" * 80)
    print(f"Method: {args.method}")
    print(f"Dataset: {args.dataset_dir}")
    print(f"K: {args.k}")
    print(f"Output: {args.output_dir}")
    print()
    
    # Load source labels to determine dataset size
    labels_dir = args.dataset_dir / "labels"
    source_labels_path = labels_dir / f"{args.split_name}.jsonl"
    
    if not source_labels_path.exists():
        print(f"[ERROR] Source labels not found: {source_labels_path}")
        sys.exit(1)
    
    # Count samples
    n_samples = 0
    with source_labels_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n_samples += 1
    
    print(f"[INFO] Dataset size: {n_samples} samples")
    print()
    
    # Generate K-fold splits
    print(f"[1/3] Generating {args.k}-fold splits...")
    try:
        folds = k_fold_cross_validation(
            dataset_size=n_samples,
            k=args.k,
            shuffle=True,
            random_seed=args.cv_seed
        )
        print(f"[OK] Generated {len(folds)} folds")
        for i, (train_idx, val_idx) in enumerate(folds):
            print(f"  Fold {i+1}: train={len(train_idx)}, val={len(val_idx)}")
    except Exception as e:
        print(f"[ERROR] Failed to generate folds: {e}")
        sys.exit(1)
    
    print()
    
    # Create fold labels and run experiments
    print("[2/3] Running experiments for each fold...")
    eval_reports = []
    for fold_idx, (train_indices, val_indices) in enumerate(folds):
        try:
            # Create fold labels
            train_labels_path, val_labels_path = create_fold_labels(
                dataset_dir=args.dataset_dir,
                fold_idx=fold_idx,
                train_indices=train_indices,
                val_indices=val_indices,
                output_dir=args.output_dir,
                split_name=args.split_name
            )
            
            fold_labels_dir = train_labels_path.parent
            
            # Run experiment
            result = run_experiment_for_fold(
                method_name=args.method,
                dataset_dir=args.dataset_dir,
                fold_idx=fold_idx,
                fold_labels_dir=fold_labels_dir,
                output_dir=args.output_dir,
                track=args.track,
                global_seed=args.global_seed,
                dl_model_path=args.dl_model_path,
                ml_model_path=args.ml_model_path,
                pinn_model_path=args.pinn_model_path,
            )
            eval_reports.append(result["eval_report"])
            print(f"  [OK] Completed fold {fold_idx + 1}/{args.k}")
        except Exception as e:
            print(f"  [ERROR] Failed fold {fold_idx + 1}: {e}")
            if not args.resume:
                sys.exit(1)
    
    print(f"[OK] Completed {len(eval_reports)} folds")
    print()
    
    # Aggregate results
    print("[3/3] Aggregating results across folds...")
    try:
        aggregated = aggregate_kfold_results(
            eval_reports=eval_reports,
            output_dir=args.output_dir,
            method_name=args.method,
            metrics=args.metrics,
            split="val"
        )
        print("[OK] Results aggregated")
        
        # Print summary
        print("\n" + "=" * 80)
        print("K-Fold Cross-Validation Results Summary")
        print("=" * 80)
        for metric, metric_data in aggregated["metrics"].items():
            print(f"\n{metric}:")
            print(f"  Mean: {metric_data['mean']:.6f} ± {metric_data['std']:.6f}")
            print(f"  95% CI: [{metric_data['bootstrap_ci']['lower']:.6f}, {metric_data['bootstrap_ci']['upper']:.6f}]")
            print(f"  Range: [{metric_data['min']:.6f}, {metric_data['max']:.6f}]")
    except Exception as e:
        print(f"[ERROR] Failed to aggregate results: {e}")
        sys.exit(1)
    
    print()
    print("=" * 80)
    print(f"[DONE] K-fold cross-validation completed")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()

