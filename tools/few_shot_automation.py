#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Few-Shot Learning Curve Automation Script (Publication-Grade)

Automates the complete few-shot learning curve pipeline:
1. Generate views for different training set sizes (50, 100, 200, 500, ...)
2. Run training and evaluation for each size
3. Generate learning curves (CSV + visualization)

Implements Benchmark requirement: "Performance curves for train={50,100,200,500,...}"

Design principles:
- Closed-loop: Full automation with verification
- Robustness: Error handling, resume capability
- Publication-grade: All outputs ready for papers

Usage:
    python tools/few_shot_automation.py \
        --method resnet18 \
        --dataset_dir out/vis512_v4_publication_mini \
        --train_sizes 50 100 200 500 \
        --output_dir runs/few_shot_curves \
        --track srgb
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.learning_curves import plot_few_shot_curve
from tools.experiment_design import few_shot_learning_curve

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


def create_few_shot_view(
    dataset_dir: Path,
    view_name: str,
    train_size: int,
    limit_seed: int = 2025,
    preset: str = "raw2srgb"
) -> Path:
    """
    Create a few-shot view with limited training set size.
    
    Args:
        dataset_dir: Dataset directory
        view_name: Name for the view
        train_size: Training set size limit
        limit_seed: Seed for deterministic sampling
        preset: Protocol preset (raw2srgb or srgb2raw)
    
    Returns:
        Path to the created view labels directory
    """
    view_output_dir = dataset_dir / "views" / view_name
    
    # Check if view already exists
    if view_output_dir.exists() and (view_output_dir / "labels" / "train.jsonl").exists():
        print(f"  [SKIP] View already exists: {view_name}")
        return view_output_dir / "labels"
    
    cmd = [
        sys.executable, str(ROOT / "tools" / "make_protocol_view.py"),
        "--dataset_dir", str(dataset_dir),
        "--name", view_name,
        "--preset", preset,
        "--limit", f"train={train_size}",
        "--limit_seed", str(limit_seed),
    ]
    
    print(f"  [CREATE] Creating view: {view_name} (train_size={train_size})")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    
    if result.returncode != 0:
        raise RuntimeError(f"Failed to create view {view_name}: {result.stderr}")
    
    labels_dir = view_output_dir / "labels"
    if not labels_dir.exists():
        raise RuntimeError(f"View labels directory not created: {labels_dir}")
    
    return labels_dir


def run_experiment_for_view(
    method_name: str,
    dataset_dir: Path,
    view_name: str,
    labels_dir: Path,
    output_dir: Path,
    track: str = "image",
    global_seed: int = 42,
    dl_model_path: Optional[Path] = None,
    ml_model_path: Optional[Path] = None,
    pinn_model_path: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Run training and evaluation for a specific view.
    
    Returns:
        Dictionary with paths to predictions and evaluation results
    """
    view_output_dir = output_dir / view_name
    view_output_dir.mkdir(parents=True, exist_ok=True)
    
    pred_dir = view_output_dir / "preds"
    eval_output_file = view_output_dir / "eval_report.json"
    per_sample_errors_file = view_output_dir / "per_sample_errors.jsonl"
    
    # Check if already completed
    if eval_output_file.exists() and per_sample_errors_file.exists():
        print(f"  [SKIP] Experiment already completed for {view_name}")
        return {
            "pred_dir": pred_dir,
            "eval_report": eval_output_file,
            "per_sample_errors": per_sample_errors_file,
        }
    
    # For deep learning methods, need to train first
    if method_name.startswith(("resnet", "efficientnet", "vit", "convnext", "regnet", 
                                "mobilenet", "densenet", "swin", "resnext", "customcnn")):
        if dl_model_path is None:
            # Train the model
            train_output_dir = view_output_dir / "model"
            train_cmd = [
                sys.executable, str(ROOT / "baselines" / "train_dl_baseline.py"),
                "--model_name", method_name,
                "--train_labels", str(labels_dir / "train.jsonl"),
                "--val_labels", str(labels_dir / "val.jsonl"),
                "--dataset_dir", str(dataset_dir),
                "--track", track,
                "--save_dir", str(train_output_dir),
                "--global_seed", str(global_seed),
            ]
            print(f"  [TRAIN] Training {method_name} for {view_name}...")
            train_result = subprocess.run(train_cmd, capture_output=True, text=True, cwd=ROOT)
            if train_result.returncode != 0:
                raise RuntimeError(f"Training failed for {view_name}: {train_result.stderr}")
            dl_model_path = train_output_dir
    
    # For ML methods, need to train first
    elif method_name in ("randomforest", "svr", "xgboost", "gradientboosting", "ridge"):
        if ml_model_path is None:
            train_output_dir = view_output_dir / "model"
            train_cmd = [
                sys.executable, str(ROOT / "baselines" / "train_ml_baseline.py"),
                "--model_type", method_name,
                "--train_labels", str(labels_dir / "train.jsonl"),
                "--val_labels", str(labels_dir / "val.jsonl"),
                "--dataset_dir", str(dataset_dir),
                "--track", track,
                "--save_dir", str(train_output_dir),
                "--global_seed", str(global_seed),
            ]
            print(f"  [TRAIN] Training {method_name} for {view_name}...")
            train_result = subprocess.run(train_cmd, capture_output=True, text=True, cwd=ROOT)
            if train_result.returncode != 0:
                raise RuntimeError(f"Training failed for {view_name}: {train_result.stderr}")
            ml_model_path = train_output_dir
    
    # For PINN methods, need to train first
    elif method_name.startswith(("standardpinn", "hardconstraintpinn", "physicsinformed",
                                  "fourierpinn", "radialawarepinn", "multiscalepinn",
                                  "attentionpinn", "hybridpinn")):
        if pinn_model_path is None:
            train_output_dir = view_output_dir / "model"
            # Extract variant from method name
            variant = method_name.replace("pinn", "").replace("standard", "standard")
            train_cmd = [
                sys.executable, str(ROOT / "baselines" / "train_pinn_baseline.py"),
                "--model_name", "pinn",
                "--variant", variant,
                "--train_labels", str(labels_dir / "train.jsonl"),
                "--val_labels", str(labels_dir / "val.jsonl"),
                "--dataset_dir", str(dataset_dir),
                "--track", track,
                "--save_dir", str(train_output_dir),
                "--global_seed", str(global_seed),
            ]
            print(f"  [TRAIN] Training {method_name} for {view_name}...")
            train_result = subprocess.run(train_cmd, capture_output=True, text=True, cwd=ROOT)
            if train_result.returncode != 0:
                raise RuntimeError(f"Training failed for {view_name}: {train_result.stderr}")
            pinn_model_path = train_output_dir
    
    # Run predictions
    run_probes_cmd = [
        sys.executable, str(ROOT / "tools" / "run_probes.py"),
        "--dataset_dir", str(dataset_dir),
        "--labels_dir", str(labels_dir),
        "--methods", method_name,
        "--track", track,
        "--out_dir", str(pred_dir),
        "--global_seed", str(global_seed),
    ]
    if dl_model_path:
        run_probes_cmd.extend(["--dl_model_path", str(dl_model_path)])
    if ml_model_path:
        run_probes_cmd.extend(["--ml_model_path", str(ml_model_path)])
    if pinn_model_path:
        run_probes_cmd.extend(["--pinn_model_path", str(pinn_model_path)])
    
    print(f"  [PREDICT] Running predictions for {view_name}...")
    pred_result = subprocess.run(run_probes_cmd, capture_output=True, text=True, cwd=ROOT)
    if pred_result.returncode != 0:
        raise RuntimeError(f"Prediction failed for {view_name}: {pred_result.stderr}")
    
    # Run evaluation
    evaluate_cmd = [
        sys.executable, str(ROOT / "benchmark" / "evaluate.py"),
        "--dataset_dir", str(dataset_dir),
        "--labels_dir", str(labels_dir),
        "--pred_dir", str(pred_dir),
        "--output", str(eval_output_file),
        "--save_per_sample_errors", str(per_sample_errors_file),
    ]
    
    print(f"  [EVALUATE] Evaluating {view_name}...")
    eval_result = subprocess.run(evaluate_cmd, capture_output=True, text=True, cwd=ROOT)
    if eval_result.returncode != 0:
        raise RuntimeError(f"Evaluation failed for {view_name}: {eval_result.stderr}")
    
    return {
        "pred_dir": pred_dir,
        "eval_report": eval_output_file,
        "per_sample_errors": per_sample_errors_file,
    }


def generate_few_shot_curves(
    train_sizes: List[int],
    eval_reports: List[Path],
    output_dir: Path,
    method_name: str,
    metrics: List[str] = ["R_rel_err", "center_px_err"],
    splits: List[str] = ["test_iid"]
) -> None:
    """
    Generate few-shot learning curves from evaluation reports.
    
    Args:
        train_sizes: List of training set sizes
        eval_reports: List of evaluation report paths (one per train size)
        output_dir: Output directory
        method_name: Method name
        metrics: Metrics to plot
        splits: Splits to analyze
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load evaluation results
    all_results: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for metric in metrics:
        all_results[metric] = {}
        for split in splits:
            all_results[metric][split] = {}
    
    for train_size, eval_report in zip(train_sizes, eval_reports):
        if not eval_report.exists():
            print(f"  [WARN] Evaluation report not found: {eval_report}")
            continue
        
        try:
            with eval_report.open("r", encoding="utf-8") as f:
                eval_data = json.load(f)
            
            for metric in metrics:
                for split in splits:
                    split_data = eval_data.get("splits", {}).get(split, {})
                    overall_data = split_data.get("overall", {})
                    metric_value = overall_data.get(metric, {}).get("mean")
                    if metric_value is not None:
                        all_results[metric][split][train_size] = metric_value
        except Exception as e:
            print(f"  [ERROR] Failed to load {eval_report}: {e}")
            continue
    
    # Generate CSV
    csv_rows = []
    for metric in metrics:
        for split in splits:
            for train_size in train_sizes:
                if train_size in all_results[metric][split]:
                    csv_rows.append({
                        "Method": method_name,
                        "Metric": metric,
                        "Split": split,
                        "TrainSize": train_size,
                        "Value": all_results[metric][split][train_size],
                    })
    
    if csv_rows:
        df = pd.DataFrame(csv_rows)
        csv_path = output_dir / "few_shot_curves.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"  [OK] Generated CSV: {csv_path}")
    
    # Generate visualizations
    if HAS_VIS:
        _setup_publication_style()
        
        for metric in metrics:
            for split in splits:
                sizes = sorted([s for s in train_sizes if s in all_results[metric][split]])
                if len(sizes) < 2:
                    print(f"  [WARN] Insufficient data for {metric}/{split}")
                    continue
                
                values = [all_results[metric][split][s] for s in sizes]
                
                # Prepare data for few_shot_learning_curve
                results_list = []
                for train_size in sizes:
                    if train_size in all_results[metric][split]:
                        results_list.append({
                            "overall": {
                                metric: {"mean": all_results[metric][split][train_size]}
                            }
                        })
                    else:
                        results_list.append({"overall": {}})
                
                # Plot
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.plot(sizes, values, 'o-', linewidth=2, markersize=8, 
                       label="Observed", color='steelblue')
                
                # Try to fit curve
                try:
                    curve_data = few_shot_learning_curve(sizes, results_list, metric)
                    if curve_data.get("fit_type") == "exponential" and "predicted_sizes" in curve_data:
                        ax.plot(curve_data["predicted_sizes"], curve_data["predicted_metrics"],
                               '--', linewidth=1.5, alpha=0.7, label="Fitted", color='red')
                except Exception as e:
                    print(f"  [WARN] Curve fitting failed: {e}")
                
                ax.set_xlabel("Training Set Size", fontweight="bold")
                ax.set_ylabel(metric.replace("_", " ").title(), fontweight="bold")
                ax.set_title(f"Few-Shot Learning Curve: {method_name} ({split})", 
                            fontweight="bold")
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                plot_path = output_dir / f"few_shot_curve_{method_name}_{metric}_{split}.png"
                plt.tight_layout()
                plt.savefig(plot_path)
                plt.close()
                print(f"  [OK] Generated plot: {plot_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Few-Shot Learning Curve Automation",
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
        "--train_sizes",
        type=int,
        nargs="+",
        default=[50, 100, 200, 500],
        help="Training set sizes to test"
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
        "--preset",
        type=str,
        default="raw2srgb",
        choices=["raw2srgb", "srgb2raw"],
        help="Protocol preset"
    )
    parser.add_argument(
        "--limit_seed",
        type=int,
        default=2025,
        help="Seed for deterministic few-shot sampling"
    )
    parser.add_argument(
        "--global_seed",
        type=int,
        default=42,
        help="Global random seed for reproducibility"
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=["R_rel_err", "center_px_err"],
        help="Metrics to analyze"
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["test_iid"],
        help="Splits to analyze"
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
        help="Resume from existing results (skip completed experiments)"
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Few-Shot Learning Curve Automation")
    print("=" * 80)
    print(f"Method: {args.method}")
    print(f"Dataset: {args.dataset_dir}")
    print(f"Train sizes: {args.train_sizes}")
    print(f"Output: {args.output_dir}")
    print()
    
    # Create views for each training size
    print("[1/3] Creating few-shot views...")
    labels_dirs = []
    for train_size in args.train_sizes:
        view_name = f"fewshot_{args.method}_{train_size}"
        try:
            labels_dir = create_few_shot_view(
                dataset_dir=args.dataset_dir,
                view_name=view_name,
                train_size=train_size,
                limit_seed=args.limit_seed,
                preset=args.preset
            )
            labels_dirs.append((train_size, view_name, labels_dir))
        except Exception as e:
            print(f"  [ERROR] Failed to create view for train_size={train_size}: {e}")
            sys.exit(1)
    
    print(f"[OK] Created {len(labels_dirs)} views")
    print()
    
    # Run experiments for each view
    print("[2/3] Running experiments...")
    eval_reports = []
    for train_size, view_name, labels_dir in labels_dirs:
        try:
            result = run_experiment_for_view(
                method_name=args.method,
                dataset_dir=args.dataset_dir,
                view_name=view_name,
                labels_dir=labels_dir,
                output_dir=args.output_dir,
                track=args.track,
                global_seed=args.global_seed,
                dl_model_path=args.dl_model_path,
                ml_model_path=args.ml_model_path,
                pinn_model_path=args.pinn_model_path,
            )
            eval_reports.append(result["eval_report"])
            print(f"  [OK] Completed experiment for train_size={train_size}")
        except Exception as e:
            print(f"  [ERROR] Failed experiment for train_size={train_size}: {e}")
            if not args.resume:
                sys.exit(1)
    
    print(f"[OK] Completed {len(eval_reports)} experiments")
    print()
    
    # Generate learning curves
    print("[3/3] Generating learning curves...")
    try:
        generate_few_shot_curves(
            train_sizes=args.train_sizes,
            eval_reports=eval_reports,
            output_dir=args.output_dir,
            method_name=args.method,
            metrics=args.metrics,
            splits=args.splits
        )
        print("[OK] Generated learning curves")
    except Exception as e:
        print(f"[ERROR] Failed to generate curves: {e}")
        sys.exit(1)
    
    print()
    print("=" * 80)
    print(f"[DONE] Few-shot learning curve automation completed")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()

