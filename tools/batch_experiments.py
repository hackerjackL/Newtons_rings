#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch Experiment Execution Script (Publication-Grade)

Automates large-scale experiment execution:
- Generate experiment configurations from templates
- Execute experiments in batches
- Monitor progress and resource usage
- Aggregate results

Design principles:
- Closed-loop: Full automation with verification
- Robustness: Error handling, resume capability
- Publication-grade: Efficient and scalable

Usage:
    python tools/batch_experiments.py \
        --config batch_config.json \
        --output_dir runs/batch_experiments \
        --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.parallel_execution import run_parallel_experiments


def generate_experiment_configs(
    template: Dict[str, Any],
    variations: Dict[str, List[Any]]
) -> List[Dict[str, Any]]:
    """
    Generate experiment configurations from template and variations.
    
    Args:
        template: Base experiment configuration
        variations: Dict mapping parameter names to lists of values
    
    Returns:
        List of experiment configurations
    """
    import itertools
    
    # Generate all combinations
    param_names = list(variations.keys())
    param_values = list(variations.values())
    
    configs = []
    for combination in itertools.product(*param_values):
        config = template.copy()
        for param_name, param_value in zip(param_names, combination):
            # Set parameter in config (handle nested paths like "hyperparameters.learning_rate")
            if "." in param_name:
                parts = param_name.split(".")
                current = config
                for part in parts[:-1]:
                    if part not in current:
                        current[part] = {}
                    current = current[part]
                current[parts[-1]] = param_value
            else:
                config[param_name] = param_value
        
        # Generate unique ID
        config["id"] = template.get("id", "exp") + "_" + "_".join(
            f"{k}_{v}" for k, v in zip(param_names, combination)
        ).replace(".", "_").replace("-", "_").replace(" ", "_")
        
        configs.append(config)
    
    return configs


def load_batch_config(config_path: Path) -> Dict[str, Any]:
    """Load batch experiment configuration."""
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_experiment_manifest(
    experiments: List[Dict[str, Any]],
    output_dir: Path
) -> Path:
    """Save experiment manifest for parallel execution."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "experiments_manifest.json"
    
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(experiments, f, indent=2, ensure_ascii=False)
    
    return manifest_path


def aggregate_results(
    results: List[Dict[str, Any]],
    output_dir: Path
) -> None:
    """Aggregate experiment results into summary reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Summary CSV
    summary_rows = []
    for result in results:
        summary_rows.append({
            "ID": result.get("id"),
            "Type": result.get("type"),
            "Success": result.get("success", False),
            "Duration": result.get("duration", 0.0),
            "Error": result.get("error", ""),
        })
    
    if summary_rows:
        df = pd.DataFrame(summary_rows)
        csv_path = output_dir / "batch_summary.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"  [OK] Generated summary CSV: {csv_path}")
    
    # Detailed JSON
    json_path = output_dir / "batch_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"  [OK] Generated detailed JSON: {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch Experiment Execution",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Batch configuration JSON file"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Output directory for all experiments"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers"
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU IDs or 'auto'"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Process experiments in batches of this size (None = all at once)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing results (skip completed experiments)"
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Batch Experiment Execution")
    print("=" * 80)
    print(f"Config: {args.config}")
    print(f"Output: {args.output_dir}")
    print()
    
    # Load batch config
    print("[1/4] Loading batch configuration...")
    try:
        batch_config = load_batch_config(args.config)
        print("[OK] Configuration loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load config: {e}")
        sys.exit(1)
    
    # Generate experiment configs
    print("[2/4] Generating experiment configurations...")
    try:
        template = batch_config.get("template", {})
        variations = batch_config.get("variations", {})
        
        experiments = generate_experiment_configs(template, variations)
        print(f"[OK] Generated {len(experiments)} experiment configurations")
        
        # Save manifest
        manifest_path = save_experiment_manifest(experiments, args.output_dir)
        print(f"[OK] Saved manifest: {manifest_path}")
    except Exception as e:
        print(f"[ERROR] Failed to generate experiments: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print()
    
    # Parse GPU IDs
    gpu_ids = None
    if args.gpus:
        if args.gpus.lower() == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    gpu_ids = list(range(torch.cuda.device_count()))
                    print(f"[INFO] Auto-detected {len(gpu_ids)} GPUs: {gpu_ids}")
            except ImportError:
                pass
        else:
            gpu_ids = [int(x.strip()) for x in args.gpus.split(",")]
    
    # Run experiments
    print("[3/4] Running experiments...")
    all_results = []
    
    if args.batch_size:
        # Process in batches
        n_batches = (len(experiments) + args.batch_size - 1) // args.batch_size
        for batch_idx in range(n_batches):
            start_idx = batch_idx * args.batch_size
            end_idx = min(start_idx + args.batch_size, len(experiments))
            batch_experiments = experiments[start_idx:end_idx]
            
            print(f"\nBatch {batch_idx + 1}/{n_batches} ({len(batch_experiments)} experiments)...")
            batch_results = run_parallel_experiments(
                experiments=batch_experiments,
                max_workers=args.workers,
                gpu_ids=gpu_ids,
                use_threads=False
            )
            all_results.extend(batch_results)
            
            # Save intermediate results
            intermediate_path = args.output_dir / f"batch_{batch_idx + 1}_results.json"
            with intermediate_path.open("w", encoding="utf-8") as f:
                json.dump(batch_results, f, indent=2, ensure_ascii=False, default=str)
    else:
        # Process all at once
        all_results = run_parallel_experiments(
            experiments=experiments,
            max_workers=args.workers,
            gpu_ids=gpu_ids,
            use_threads=False
        )
    
    print()
    print(f"[OK] Completed {len(all_results)} experiments")
    
    # Aggregate results
    print("[4/4] Aggregating results...")
    try:
        aggregate_results(all_results, args.output_dir)
        print("[OK] Results aggregated")
    except Exception as e:
        print(f"[ERROR] Result aggregation failed: {e}")
        sys.exit(1)
    
    # Summary
    successful = sum(1 for r in all_results if r.get("success", False))
    failed = len(all_results) - successful
    
    print()
    print("=" * 80)
    print("Batch Experiment Summary")
    print("=" * 80)
    print(f"Total experiments: {len(all_results)}")
    print(f"Successful: {successful} ({100.0 * successful / len(all_results):.1f}%)")
    print(f"Failed: {failed} ({100.0 * failed / len(all_results):.1f}%)")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()

