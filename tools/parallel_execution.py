#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parallel Execution Framework (Publication-Grade)

Provides parallel/distributed execution support for:
- Multi-GPU training
- Batch experiment execution
- Distributed inference
- Resource management

Design principles:
- Closed-loop: Full automation with verification
- Robustness: Error handling, resource cleanup
- Publication-grade: Efficient and scalable

Usage:
    python tools/parallel_execution.py \
        --experiments experiments.json \
        --workers 4 \
        --gpus 0,1,2,3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def run_single_experiment(
    experiment_config: Dict[str, Any],
    gpu_id: Optional[int] = None
) -> Dict[str, Any]:
    """
    Run a single experiment.
    
    Args:
        experiment_config: Experiment configuration dict
        gpu_id: GPU ID to use (None = CPU or auto)
    
    Returns:
        Dictionary with experiment results
    """
    exp_id = experiment_config.get("id", "unknown")
    exp_type = experiment_config.get("type", "unknown")
    
    try:
        # Set CUDA device if specified
        env = {}
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        
        # Build command based on experiment type
        if exp_type == "train_dl":
            cmd = [
                sys.executable, str(ROOT / "baselines" / "train_dl_baseline.py"),
                "--model_name", experiment_config["model_name"],
                "--dataset_dir", str(experiment_config["dataset_dir"]),
                "--output_dir", str(experiment_config["output_dir"]),
                "--track", experiment_config.get("track", "srgb"),
                "--global_seed", str(experiment_config.get("seed", 42)),
            ]
            # Add hyperparameters
            for key, value in experiment_config.get("hyperparameters", {}).items():
                cmd.extend([f"--{key}", str(value)])
        
        elif exp_type == "train_ml":
            cmd = [
                sys.executable, str(ROOT / "baselines" / "train_ml_baseline.py"),
                "--model_type", experiment_config["model_type"],
                "--dataset_dir", str(experiment_config["dataset_dir"]),
                "--save_dir", str(experiment_config["output_dir"]),
                "--track", experiment_config.get("track", "srgb"),
                "--global_seed", str(experiment_config.get("seed", 42)),
            ]
            for key, value in experiment_config.get("hyperparameters", {}).items():
                cmd.extend([f"--{key}", str(value)])
        
        elif exp_type == "run_probes":
            cmd = [
                sys.executable, str(ROOT / "tools" / "run_probes.py"),
                "--dataset_dir", str(experiment_config["dataset_dir"]),
                "--methods", experiment_config["method"],
                "--track", experiment_config.get("track", "srgb"),
                "--out_dir", str(experiment_config["output_dir"]),
                "--global_seed", str(experiment_config.get("seed", 42)),
            ]
            if "labels_dir" in experiment_config:
                cmd.extend(["--labels_dir", str(experiment_config["labels_dir"])])
            if "dl_model_path" in experiment_config:
                cmd.extend(["--dl_model_path", str(experiment_config["dl_model_path"])])
            if "ml_model_path" in experiment_config:
                cmd.extend(["--ml_model_path", str(experiment_config["ml_model_path"])])
            if "pinn_model_path" in experiment_config:
                cmd.extend(["--pinn_model_path", str(experiment_config["pinn_model_path"])])
        
        elif exp_type == "evaluate":
            cmd = [
                sys.executable, str(ROOT / "benchmark" / "evaluate.py"),
                "--dataset_dir", str(experiment_config["dataset_dir"]),
                "--pred_dir", str(experiment_config["pred_dir"]),
                "--output", str(experiment_config["output"]),
            ]
            if "labels_dir" in experiment_config:
                cmd.extend(["--labels_dir", str(experiment_config["labels_dir"])])
            if "save_per_sample_errors" in experiment_config:
                cmd.extend(["--save_per_sample_errors", str(experiment_config["save_per_sample_errors"])])
        
        else:
            raise ValueError(f"Unknown experiment type: {exp_type}")
        
        # Run command
        start_time = time.time()
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=ROOT,
            env=env if env else None
        )
        end_time = time.time()
        
        return {
            "id": exp_id,
            "type": exp_type,
            "success": result.returncode == 0,
            "duration": end_time - start_time,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
        }
    
    except Exception as e:
        return {
            "id": exp_id,
            "type": exp_type,
            "success": False,
            "error": str(e),
        }


def run_parallel_experiments(
    experiments: List[Dict[str, Any]],
    max_workers: int = 4,
    gpu_ids: Optional[List[int]] = None,
    use_threads: bool = False
) -> List[Dict[str, Any]]:
    """
    Run experiments in parallel.
    
    Args:
        experiments: List of experiment configurations
        max_workers: Maximum number of parallel workers
        gpu_ids: List of GPU IDs to use (None = CPU or auto)
        use_threads: Use threads instead of processes (for I/O-bound tasks)
    
    Returns:
        List of experiment results
    """
    results = []
    
    # Determine executor type
    if use_threads:
        executor_class = ThreadPoolExecutor
    else:
        executor_class = ProcessPoolExecutor
    
    # Assign GPU IDs if provided
    if gpu_ids:
        gpu_assignments = [gpu_ids[i % len(gpu_ids)] for i in range(len(experiments))]
    else:
        gpu_assignments = [None] * len(experiments)
    
    with executor_class(max_workers=max_workers) as executor:
        # Submit all experiments
        future_to_exp = {
            executor.submit(run_single_experiment, exp, gpu_id): (exp, gpu_id)
            for exp, gpu_id in zip(experiments, gpu_assignments)
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_exp):
            exp, gpu_id = future_to_exp[future]
            try:
                result = future.result()
                results.append(result)
                status = "✓" if result["success"] else "✗"
                print(f"  [{status}] {result['id']} (GPU: {gpu_id}, Duration: {result.get('duration', 0):.1f}s)")
            except Exception as e:
                results.append({
                    "id": exp.get("id", "unknown"),
                    "type": exp.get("type", "unknown"),
                    "success": False,
                    "error": str(e),
                })
                print(f"  [✗] {exp.get('id', 'unknown')}: {e}")
    
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel Execution Framework",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--experiments",
        type=Path,
        required=True,
        help="JSON file containing list of experiment configurations"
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
        help="Comma-separated GPU IDs (e.g., '0,1,2,3') or 'auto' for auto-detection"
    )
    parser.add_argument(
        "--use_threads",
        action="store_true",
        help="Use threads instead of processes (for I/O-bound tasks)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file for results (default: experiments file with _results.json suffix)"
    )
    
    args = parser.parse_args()
    
    # Load experiments
    with args.experiments.open("r", encoding="utf-8") as f:
        experiments = json.load(f)
    
    if not isinstance(experiments, list):
        print("[ERROR] Experiments file must contain a JSON array")
        sys.exit(1)
    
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
                print("[WARN] PyTorch not available, cannot auto-detect GPUs")
        else:
            gpu_ids = [int(x.strip()) for x in args.gpus.split(",")]
    
    print("=" * 80)
    print("Parallel Execution Framework")
    print("=" * 80)
    print(f"Experiments: {len(experiments)}")
    print(f"Workers: {args.workers}")
    print(f"GPUs: {gpu_ids if gpu_ids else 'CPU/Auto'}")
    print()
    
    # Run experiments
    print("[1/2] Running experiments in parallel...")
    start_time = time.time()
    results = run_parallel_experiments(
        experiments=experiments,
        max_workers=args.workers,
        gpu_ids=gpu_ids,
        use_threads=args.use_threads
    )
    end_time = time.time()
    
    # Summary
    successful = sum(1 for r in results if r.get("success", False))
    failed = len(results) - successful
    
    print()
    print(f"[OK] Completed {len(results)} experiments in {end_time - start_time:.1f}s")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print()
    
    # Save results
    print("[2/2] Saving results...")
    output_path = args.output or args.experiments.parent / f"{args.experiments.stem}_results.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"[OK] Results saved to: {output_path}")
    
    print()
    print("=" * 80)
    print(f"[DONE] Parallel execution completed")
    print("=" * 80)


if __name__ == "__main__":
    main()

