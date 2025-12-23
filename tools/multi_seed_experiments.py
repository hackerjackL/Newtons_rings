#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Seed Stability Testing Framework

Automates running experiments with multiple random seeds and analyzes stability.
Implements Benchmark requirement: "≥3 seeds stability"

Usage:
    python tools/multi_seed_experiments.py \
        --method radial_fit \
        --dataset_dir out/dataset \
        --seeds 42 123 456 789 2024 \
        --output_dir runs/multi_seed_radial_fit
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def run_experiment_with_seed(
    method: str,
    dataset_dir: Path,
    seed: int,
    output_dir: Path,
    track: str = "srgb",
    **kwargs
) -> Dict[str, Path]:
    """
    Run a single experiment with a specific seed.
    
    Returns:
        Dictionary with paths to prediction files and evaluation results
    """
    seed_output_dir = output_dir / f"seed_{seed}"
    seed_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run baseline prediction
    pred_dir = seed_output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        sys.executable, "tools/run_probes.py",
        "--dataset_dir", str(dataset_dir),
        "--methods", method,
        "--track", track,
        "--out_dir", str(pred_dir),
    ]
    
    # Add method-specific arguments
    for key, value in kwargs.items():
        if value is not None:
            cmd.extend([f"--{key}", str(value)])
    
    print(f"[Seed {seed}] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    
    if result.returncode != 0:
        print(f"[Seed {seed}] ERROR: {result.stderr}")
        raise RuntimeError(f"Failed to run experiment with seed {seed}")
    
    # Run evaluation
    eval_dir = seed_output_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_json = eval_dir / "eval_results.json"
    errors_jsonl = eval_dir / "errors_per_sample.jsonl"
    
    cmd_eval = [
        sys.executable, "benchmark/evaluate.py",
        "--dataset_dir", str(dataset_dir),
        "--pred_dir", str(pred_dir),
        "--output", str(eval_json),
        "--save_per_sample_errors", str(errors_jsonl),
    ]
    
    print(f"[Seed {seed}] Evaluating...")
    result_eval = subprocess.run(cmd_eval, capture_output=True, text=True, cwd=ROOT)
    
    if result_eval.returncode != 0:
        print(f"[Seed {seed}] Evaluation ERROR: {result_eval.stderr}")
        raise RuntimeError(f"Failed to evaluate experiment with seed {seed}")
    
    return {
        "seed": seed,
        "pred_dir": pred_dir,
        "eval_json": eval_json,
        "errors_jsonl": errors_jsonl,
    }


def analyze_stability(
    seed_results: List[Dict],
    output_dir: Path,
    metric: str = "R_rel_err",
    split: str = "test_iid"
) -> Dict:
    """
    Analyze stability across multiple seeds.
    
    Returns:
        Dictionary with stability metrics
    """
    from tools.load_per_sample_errors import load_per_sample_errors
    
    # Load evaluation results for each seed
    seed_means = []
    seed_errors = []
    
    for seed_result in seed_results:
        eval_json = seed_result["eval_json"]
        if not eval_json.exists():
            continue
        
        with eval_json.open("r", encoding="utf-8") as f:
            eval_data = json.load(f)
        
        # Extract mean metric
        split_data = eval_data.get("splits", {}).get(split, {})
        overall = split_data.get("overall", {})
        metric_data = overall.get(metric, {})
        mean_val = metric_data.get("mean")
        
        if mean_val is not None:
            seed_means.append(float(mean_val))
            
            # Load per-sample errors if available
            errors_jsonl = seed_result.get("errors_jsonl")
            if errors_jsonl and errors_jsonl.exists():
                try:
                    errors = load_per_sample_errors(errors_jsonl, metric=metric, split=split)
                    seed_errors.append(errors)
                except Exception as e:
                    print(f"Warning: Failed to load per-sample errors for seed {seed_result['seed']}: {e}")
    
    if len(seed_means) == 0:
        return {"error": "No valid results found"}
    
    seed_means = np.array(seed_means)
    
    # Compute stability metrics
    stability = {
        "n_seeds": len(seed_means),
        "mean": float(np.mean(seed_means)),
        "std": float(np.std(seed_means)),
        "min": float(np.min(seed_means)),
        "max": float(np.max(seed_means)),
        "range": float(np.max(seed_means) - np.min(seed_means)),
        "cv": float(np.std(seed_means) / np.mean(seed_means)) if np.mean(seed_means) > 0 else float("inf"),
        "per_seed_means": seed_means.tolist(),
    }
    
    # If we have per-sample errors, compute more detailed statistics
    if len(seed_errors) > 0:
        # Combine all errors across seeds
        all_errors = np.concatenate(seed_errors)
        stability["combined_mean"] = float(np.mean(all_errors))
        stability["combined_std"] = float(np.std(all_errors))
        stability["combined_n_samples"] = len(all_errors)
        
        # Bootstrap CI on combined data
        from tools.statistical_analysis import bootstrap_confidence_interval
        ci = bootstrap_confidence_interval(all_errors, confidence=0.95)
        stability["combined_ci_95"] = {
            "mean": ci.mean,
            "lower": ci.lower,
            "upper": ci.upper,
        }
    
    return stability


def generate_stability_report(
    seed_results: List[Dict],
    output_dir: Path,
    method_name: str,
    metrics: List[str] = ["R_rel_err", "center_px_err"],
    splits: Optional[List[str]] = None
) -> None:
    """Generate comprehensive stability report."""
    report = {
        "method": method_name,
        "n_seeds": len(seed_results),
        "seeds": [r["seed"] for r in seed_results],
        "stability_analysis": {},
    }
    
    # Determine splits
    if splits is None:
        # Load from first seed result
        eval_json = seed_results[0]["eval_json"]
        if eval_json.exists():
            with eval_json.open("r", encoding="utf-8") as f:
                eval_data = json.load(f)
            splits = list(eval_data.get("splits", {}).keys())
        else:
            splits = ["test_iid"]
    
    # Analyze stability for each metric and split
    for metric in metrics:
        report["stability_analysis"][metric] = {}
        for split in splits:
            stability = analyze_stability(seed_results, output_dir, metric, split)
            report["stability_analysis"][metric][split] = stability
    
    # Save report
    report_path = output_dir / "stability_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\n[INFO] Stability report saved to: {report_path}")
    
    # Print summary
    print("\n[STABILITY SUMMARY]")
    for metric in metrics:
        print(f"\n{metric}:")
        for split in splits:
            stability = report["stability_analysis"][metric][split]
            if "error" not in stability:
                print(f"  {split}:")
                print(f"    Mean: {stability['mean']:.6f} ± {stability['std']:.6f}")
                print(f"    Range: [{stability['min']:.6f}, {stability['max']:.6f}]")
                print(f"    CV: {stability['cv']:.4f}")
                if "combined_ci_95" in stability:
                    ci = stability["combined_ci_95"]
                    print(f"    Combined CI95: [{ci['lower']:.6f}, {ci['upper']:.6f}]")
    
    # Save CSV summary
    csv_path = output_dir / "stability_summary.csv"
    import csv
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "split", "mean", "std", "min", "max", "range", "cv", "n_seeds"])
        for metric in metrics:
            for split in splits:
                stability = report["stability_analysis"][metric][split]
                if "error" not in stability:
                    writer.writerow([
                        metric,
                        split,
                        f"{stability['mean']:.6f}",
                        f"{stability['std']:.6f}",
                        f"{stability['min']:.6f}",
                        f"{stability['max']:.6f}",
                        f"{stability['range']:.6f}",
                        f"{stability['cv']:.4f}",
                        stability['n_seeds'],
                    ])
    print(f"\n[INFO] CSV summary saved to: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Seed Stability Testing Framework"
    )
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        help="Baseline method name (e.g., radial_fit, resnet18)"
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        required=True,
        help="Dataset directory"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 123, 456],
        help="Random seeds to test (default: 42 123 456)"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for all seed results"
    )
    parser.add_argument(
        "--track",
        type=str,
        default="srgb",
        help="Image track (default: srgb)"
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
        default=None,
        help="Splits to analyze (default: all splits in dataset)"
    )
    
    args = parser.parse_args()
    
    print(f"[INFO] Running multi-seed experiments for method: {args.method}")
    print(f"[INFO] Seeds: {args.seeds}")
    print(f"[INFO] Output directory: {args.output_dir}")
    
    # Run experiments for each seed
    seed_results = []
    for seed in args.seeds:
        try:
            result = run_experiment_with_seed(
                method=args.method,
                dataset_dir=args.dataset_dir,
                seed=seed,
                output_dir=args.output_dir,
                track=args.track,
            )
            seed_results.append(result)
            print(f"[Seed {seed}] Completed successfully")
        except Exception as e:
            print(f"[Seed {seed}] Failed: {e}")
            continue
    
    if len(seed_results) == 0:
        print("[ERROR] No successful experiments")
        sys.exit(1)
    
    # Generate stability report
    print(f"\n[INFO] Analyzing stability across {len(seed_results)} seeds...")
    generate_stability_report(
        seed_results,
        args.output_dir,
        args.method,
        args.metrics,
        args.splits
    )


if __name__ == "__main__":
    main()

