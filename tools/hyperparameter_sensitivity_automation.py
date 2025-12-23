#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hyperparameter Sensitivity Analysis Automation Script (Publication-Grade)

Automates hyperparameter sensitivity analysis:
1. Generate hyperparameter value grids
2. Run training/evaluation for each hyperparameter value
3. Analyze sensitivity (correlation, variance, best/worst)
4. Generate visualizations (heatmaps, curves)

Design principles:
- Closed-loop: Full automation with verification
- Robustness: Error handling, resume capability
- Publication-grade: All outputs ready for papers

Usage:
    python tools/hyperparameter_sensitivity_automation.py \
        --method resnet18 \
        --param_name learning_rate \
        --param_values 1e-5 5e-5 1e-4 5e-4 1e-3 \
        --dataset_dir out/vis512_v4_publication_mini \
        --output_dir runs/hyperparameter_sensitivity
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

from tools.experiment_design import hyperparameter_sensitivity_analysis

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


def generate_param_grid(
    param_name: str,
    param_values: List[Any],
    search_type: str = "grid"
) -> List[Dict[str, Any]]:
    """
    Generate hyperparameter grid.
    
    Args:
        param_name: Name of parameter to vary
        param_values: List of parameter values to test
        search_type: "grid" (exhaustive) or "random" (random sampling)
    
    Returns:
        List of parameter configurations
    """
    configs = []
    for value in param_values:
        configs.append({param_name: value})
    return configs


def run_experiment_for_hyperparameter(
    method_name: str,
    dataset_dir: Path,
    param_config: Dict[str, Any],
    output_dir: Path,
    track: str = "srgb",
    global_seed: int = 42,
    base_hyperparameters: Optional[Dict[str, Any]] = None,
    dl_model_path: Optional[Path] = None,
    ml_model_path: Optional[Path] = None,
    pinn_model_path: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Run training and evaluation for a specific hyperparameter configuration.
    
    Returns:
        Dictionary with paths to predictions and evaluation results
    """
    # Create config identifier
    param_name = list(param_config.keys())[0]
    param_value = param_config[param_name]
    config_id = f"{param_name}_{param_value}"
    # Sanitize config_id for filesystem
    config_id = str(config_id).replace(".", "_").replace("-", "_").replace(" ", "_")
    
    config_output_dir = output_dir / config_id
    config_output_dir.mkdir(parents=True, exist_ok=True)
    
    pred_dir = config_output_dir / "preds"
    eval_output_file = config_output_dir / "eval_report.json"
    per_sample_errors_file = config_output_dir / "per_sample_errors.jsonl"
    
    # Check if already completed
    if eval_output_file.exists() and per_sample_errors_file.exists():
        print(f"  [SKIP] Experiment already completed for {config_id}")
        return {
            "pred_dir": pred_dir,
            "eval_report": eval_output_file,
            "per_sample_errors": per_sample_errors_file,
            "config": param_config,
        }
    
    # Merge base hyperparameters with param_config
    hyperparams = (base_hyperparameters or {}).copy()
    hyperparams.update(param_config)
    
    # For deep learning methods, need to train first
    if method_name.startswith(("resnet", "efficientnet", "vit", "convnext", "regnet", 
                                "mobilenet", "densenet", "swin", "resnext", "customcnn")):
        if dl_model_path is None:
            train_output_dir = config_output_dir / "model"
            train_cmd = [
                sys.executable, str(ROOT / "baselines" / "train_dl_baseline.py"),
                "--model_name", method_name,
                "--dataset_dir", str(dataset_dir),
                "--track", track,
                "--save_dir", str(train_output_dir),
                "--global_seed", str(global_seed),
            ]
            # Add hyperparameters
            if "learning_rate" in hyperparams:
                train_cmd.extend(["--learning_rate", str(hyperparams["learning_rate"])])
            if "batch_size" in hyperparams:
                train_cmd.extend(["--batch_size", str(hyperparams["batch_size"])])
            if "num_epochs" in hyperparams:
                train_cmd.extend(["--num_epochs", str(hyperparams["num_epochs"])])
            if "weight_decay" in hyperparams:
                train_cmd.extend(["--weight_decay", str(hyperparams["weight_decay"])])
            
            print(f"  [TRAIN] Training {method_name} for {config_id}...")
            train_result = subprocess.run(train_cmd, capture_output=True, text=True, cwd=ROOT)
            if train_result.returncode != 0:
                raise RuntimeError(f"Training failed for {config_id}: {train_result.stderr}")
            dl_model_path = train_output_dir
    
    # For ML methods, need to train first
    elif method_name in ("randomforest", "svr", "xgboost", "gradientboosting", "ridge"):
        if ml_model_path is None:
            train_output_dir = config_output_dir / "model"
            train_cmd = [
                sys.executable, str(ROOT / "baselines" / "train_ml_baseline.py"),
                "--model_type", method_name,
                "--dataset_dir", str(dataset_dir),
                "--track", track,
                "--save_dir", str(train_output_dir),
                "--global_seed", str(global_seed),
            ]
            # Add hyperparameters (ML-specific)
            if "n_estimators" in hyperparams:
                train_cmd.extend(["--n_estimators", str(hyperparams["n_estimators"])])
            if "max_depth" in hyperparams:
                train_cmd.extend(["--max_depth", str(hyperparams["max_depth"])])
            if "C" in hyperparams:
                train_cmd.extend(["--C", str(hyperparams["C"])])
            
            print(f"  [TRAIN] Training {method_name} for {config_id}...")
            train_result = subprocess.run(train_cmd, capture_output=True, text=True, cwd=ROOT)
            if train_result.returncode != 0:
                raise RuntimeError(f"Training failed for {config_id}: {train_result.stderr}")
            ml_model_path = train_output_dir
    
    # For PINN methods, need to train first
    elif method_name.startswith(("standardpinn", "hardconstraintpinn", "physicsinformed",
                                  "fourierpinn", "radialawarepinn", "multiscalepinn",
                                  "attentionpinn", "hybridpinn")):
        if pinn_model_path is None:
            train_output_dir = config_output_dir / "model"
            variant = method_name.replace("pinn", "").replace("standard", "standard")
            train_cmd = [
                sys.executable, str(ROOT / "baselines" / "train_pinn_baseline.py"),
                "--model_name", "pinn",
                "--variant", variant,
                "--dataset_dir", str(dataset_dir),
                "--track", track,
                "--save_dir", str(train_output_dir),
                "--global_seed", str(global_seed),
            ]
            # Add hyperparameters
            if "learning_rate" in hyperparams:
                train_cmd.extend(["--learning_rate", str(hyperparams["learning_rate"])])
            if "physics_loss_weight" in hyperparams:
                train_cmd.extend(["--physics_loss_weight", str(hyperparams["physics_loss_weight"])])
            
            print(f"  [TRAIN] Training {method_name} for {config_id}...")
            train_result = subprocess.run(train_cmd, capture_output=True, text=True, cwd=ROOT)
            if train_result.returncode != 0:
                raise RuntimeError(f"Training failed for {config_id}: {train_result.stderr}")
            pinn_model_path = train_output_dir
    
    # Run predictions
    labels_dir = dataset_dir / "labels"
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
    
    print(f"  [PREDICT] Running predictions for {config_id}...")
    pred_result = subprocess.run(run_probes_cmd, capture_output=True, text=True, cwd=ROOT)
    if pred_result.returncode != 0:
        raise RuntimeError(f"Prediction failed for {config_id}: {pred_result.stderr}")
    
    # Run evaluation
    evaluate_cmd = [
        sys.executable, str(ROOT / "benchmark" / "evaluate.py"),
        "--dataset_dir", str(dataset_dir),
        "--labels_dir", str(labels_dir),
        "--pred_dir", str(pred_dir),
        "--output", str(eval_output_file),
        "--save_per_sample_errors", str(per_sample_errors_file),
    ]
    
    print(f"  [EVALUATE] Evaluating {config_id}...")
    eval_result = subprocess.run(evaluate_cmd, capture_output=True, text=True, cwd=ROOT)
    if eval_result.returncode != 0:
        raise RuntimeError(f"Evaluation failed for {config_id}: {eval_result.stderr}")
    
    return {
        "pred_dir": pred_dir,
        "eval_report": eval_output_file,
        "per_sample_errors": per_sample_errors_file,
        "config": param_config,
    }


def analyze_sensitivity(
    param_name: str,
    param_values: List[Any],
    eval_reports: List[Path],
    metric: str = "R_rel_err",
    split: str = "test_iid"
) -> Dict[str, Any]:
    """
    Analyze hyperparameter sensitivity from evaluation reports.
    
    Returns:
        Sensitivity analysis results
    """
    # Load evaluation results
    results = []
    for eval_report in eval_reports:
        if not eval_report.exists():
            continue
        try:
            with eval_report.open("r", encoding="utf-8") as f:
                eval_data = json.load(f)
            results.append(eval_data)
        except Exception as e:
            print(f"  [WARN] Failed to load {eval_report}: {e}")
            continue
    
    if len(results) != len(param_values):
        print(f"  [WARN] Number of results ({len(results)}) != number of param values ({len(param_values)})")
    
    # Analyze sensitivity
    sensitivity_result = hyperparameter_sensitivity_analysis(
        base_config={},
        param_name=param_name,
        param_values=param_values,
        metric_name=metric,
        results=results
    )
    
    return sensitivity_result


def generate_visualizations(
    sensitivity_result: Dict[str, Any],
    output_dir: Path,
    method_name: str
) -> None:
    """Generate sensitivity visualization plots."""
    if not HAS_VIS:
        print("[WARN] Matplotlib not available. Skipping visualizations.")
        return
    
    _setup_publication_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    param_name = sensitivity_result["param_name"]
    metric_name = sensitivity_result["metric_name"]
    param_values = sensitivity_result["param_values"]
    metric_values = sensitivity_result["metric_values"]
    
    # Filter valid values
    valid_pairs = [(pv, mv) for pv, mv in zip(param_values, metric_values) 
                   if mv is not None and np.isfinite(mv)]
    if len(valid_pairs) < 2:
        print(f"  [WARN] Insufficient valid data for visualization")
        return
    
    valid_params, valid_metrics = zip(*valid_pairs)
    
    # 1. Sensitivity curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(valid_params, valid_metrics, 'o-', linewidth=2, markersize=8, 
           color='steelblue', label="Observed")
    
    # Add best/worst markers
    best_val = sensitivity_result.get("best_param_value")
    best_metric = sensitivity_result.get("best_metric_value")
    worst_val = sensitivity_result.get("worst_param_value")
    worst_metric = sensitivity_result.get("worst_metric_value")
    
    if best_val is not None and best_metric is not None:
        ax.plot(best_val, best_metric, 'o', markersize=12, color='green', 
               label=f"Best ({best_val})", zorder=5)
    if worst_val is not None and worst_metric is not None:
        ax.plot(worst_val, worst_metric, 'o', markersize=12, color='red', 
               label=f"Worst ({worst_val})", zorder=5)
    
    ax.set_xlabel(param_name.replace("_", " ").title(), fontweight="bold")
    ax.set_ylabel(metric_name.replace("_", " ").title(), fontweight="bold")
    ax.set_title(f"Hyperparameter Sensitivity: {method_name}", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add correlation text
    correlation = sensitivity_result.get("correlation")
    if correlation is not None and np.isfinite(correlation):
        ax.text(0.05, 0.95, f"Correlation: {correlation:.3f}\nSensitivity: {sensitivity_result.get('sensitivity', 'unknown')}",
               transform=ax.transAxes, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plot_path = output_dir / f"sensitivity_curve_{param_name}_{metric_name}.png"
    plt.savefig(plot_path)
    plt.close()
    print(f"  [OK] Generated sensitivity curve: {plot_path.name}")


def generate_reports(
    sensitivity_result: Dict[str, Any],
    output_dir: Path,
    method_name: str
) -> None:
    """Generate CSV and JSON reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # CSV report
    csv_rows = []
    param_name = sensitivity_result["param_name"]
    param_values = sensitivity_result["param_values"]
    metric_values = sensitivity_result["metric_values"]
    
    for pv, mv in zip(param_values, metric_values):
        csv_rows.append({
            "Method": method_name,
            "Parameter": param_name,
            "ParameterValue": pv,
            "Metric": sensitivity_result["metric_name"],
            "MetricValue": mv,
        })
    
    if csv_rows:
        df = pd.DataFrame(csv_rows)
        csv_path = output_dir / f"sensitivity_{param_name}_{sensitivity_result['metric_name']}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"  [OK] Generated CSV: {csv_path}")
    
    # JSON report
    json_path = output_dir / f"sensitivity_{param_name}_{sensitivity_result['metric_name']}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(sensitivity_result, f, indent=2, ensure_ascii=False, default=str)
    print(f"  [OK] Generated JSON: {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hyperparameter Sensitivity Analysis Automation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        help="Baseline method name"
    )
    parser.add_argument(
        "--param_name",
        type=str,
        required=True,
        help="Hyperparameter name to vary (e.g., learning_rate, batch_size)"
    )
    parser.add_argument(
        "--param_values",
        type=str,
        nargs="+",
        required=True,
        help="List of parameter values to test (e.g., 1e-5 5e-5 1e-4 5e-4 1e-3)"
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        required=True,
        help="Dataset directory"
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
        "--global_seed",
        type=int,
        default=42,
        help="Global random seed for reproducibility"
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="R_rel_err",
        help="Metric to analyze"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test_iid",
        help="Split to analyze"
    )
    parser.add_argument(
        "--base_hyperparameters",
        type=str,
        default=None,
        help="JSON string of base hyperparameters (e.g., '{\"batch_size\": 16}')"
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
    
    # Parse param values (handle numeric strings)
    param_values = []
    for pv in args.param_values:
        try:
            # Try to parse as float
            if "e" in pv.lower() or "." in pv:
                param_values.append(float(pv))
            else:
                param_values.append(int(pv))
        except ValueError:
            # Keep as string
            param_values.append(pv)
    
    # Parse base hyperparameters
    base_hyperparameters = {}
    if args.base_hyperparameters:
        try:
            base_hyperparameters = json.loads(args.base_hyperparameters)
        except json.JSONDecodeError:
            print(f"[WARN] Failed to parse base_hyperparameters: {args.base_hyperparameters}")
    
    print("=" * 80)
    print("Hyperparameter Sensitivity Analysis Automation")
    print("=" * 80)
    print(f"Method: {args.method}")
    print(f"Parameter: {args.param_name}")
    print(f"Values: {param_values}")
    print(f"Output: {args.output_dir}")
    print()
    
    # Generate parameter grid
    print("[1/3] Generating parameter grid...")
    param_configs = generate_param_grid(args.param_name, param_values)
    print(f"[OK] Generated {len(param_configs)} configurations")
    print()
    
    # Run experiments
    print("[2/3] Running experiments for each hyperparameter value...")
    eval_reports = []
    for param_config in param_configs:
        try:
            result = run_experiment_for_hyperparameter(
                method_name=args.method,
                dataset_dir=args.dataset_dir,
                param_config=param_config,
                output_dir=args.output_dir,
                track=args.track,
                global_seed=args.global_seed,
                base_hyperparameters=base_hyperparameters,
                dl_model_path=args.dl_model_path,
                ml_model_path=args.ml_model_path,
                pinn_model_path=args.pinn_model_path,
            )
            eval_reports.append(result["eval_report"])
            param_value = param_config[args.param_name]
            print(f"  [OK] Completed experiment for {args.param_name}={param_value}")
        except Exception as e:
            print(f"  [ERROR] Failed experiment for {param_config}: {e}")
            if not args.resume:
                sys.exit(1)
    
    print(f"[OK] Completed {len(eval_reports)} experiments")
    print()
    
    # Analyze sensitivity
    print("[3/3] Analyzing sensitivity...")
    try:
        sensitivity_result = analyze_sensitivity(
            param_name=args.param_name,
            param_values=param_values,
            eval_reports=eval_reports,
            metric=args.metric,
            split=args.split
        )
        
        # Generate reports and visualizations
        generate_reports(sensitivity_result, args.output_dir, args.method)
        generate_visualizations(sensitivity_result, args.output_dir, args.method)
        
        print("[OK] Sensitivity analysis completed")
        
        # Print summary
        print("\n" + "=" * 80)
        print("Hyperparameter Sensitivity Analysis Summary")
        print("=" * 80)
        print(f"Parameter: {sensitivity_result['param_name']}")
        print(f"Metric: {sensitivity_result['metric_name']}")
        print(f"Correlation: {sensitivity_result.get('correlation', 'N/A'):.4f}")
        print(f"Sensitivity: {sensitivity_result.get('sensitivity', 'unknown')}")
        print(f"Best value: {sensitivity_result.get('best_param_value', 'N/A')} "
              f"(metric: {sensitivity_result.get('best_metric_value', 'N/A'):.6f})")
        print(f"Worst value: {sensitivity_result.get('worst_param_value', 'N/A')} "
              f"(metric: {sensitivity_result.get('worst_metric_value', 'N/A'):.6f})")
    except Exception as e:
        print(f"[ERROR] Sensitivity analysis failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print()
    print("=" * 80)
    print(f"[DONE] Hyperparameter sensitivity analysis completed")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()

