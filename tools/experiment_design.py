#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment Design Tools (Publication-Grade)

Provides:
- Ablation study framework
- Hyperparameter sensitivity analysis
- Few-shot learning curves
- K-fold cross-validation
- Experiment configuration recording

Design principles:
- Closed-loop: Input validation → Processing → Output → Verification
- Robustness: Error handling, reproducibility
- Publication-grade: Rigorous experimental design
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@dataclass
class ExperimentConfig:
    """Experiment configuration with full metadata."""
    experiment_id: str
    timestamp: str
    method_name: str
    hyperparameters: Dict[str, Any]
    dataset_config: Dict[str, Any]
    random_seed: int
    environment: Dict[str, str]
    git_commit: Optional[str] = None
    notes: Optional[str] = None


@dataclass
class AblationComponent:
    """Component for ablation study."""
    name: str
    enabled: bool
    description: str


class ExperimentRecorder:
    """Record and manage experiment configurations."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.configs_dir = self.output_dir / "configs"
        self.configs_dir.mkdir(exist_ok=True)
        self.results_dir = self.output_dir / "results"
        self.results_dir.mkdir(exist_ok=True)
    
    def record_experiment(
        self,
        method_name: str,
        hyperparameters: Dict[str, Any],
        dataset_config: Dict[str, Any],
        random_seed: int = 42,
        notes: Optional[str] = None
    ) -> ExperimentConfig:
        """Record experiment configuration."""
        import platform
        import subprocess
        
        # Get environment info
        env = {
            "python_version": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
        }
        
        # Try to get git commit
        git_commit = None
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=ROOT
            )
            if result.returncode == 0:
                git_commit = result.stdout.strip()
        except:
            pass
        
        # Create experiment config
        exp_id = f"{method_name}_{int(time.time())}"
        config = ExperimentConfig(
            experiment_id=exp_id,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            method_name=method_name,
            hyperparameters=hyperparameters,
            dataset_config=dataset_config,
            random_seed=random_seed,
            environment=env,
            git_commit=git_commit,
            notes=notes,
        )
        
        # Save config
        config_path = self.configs_dir / f"{exp_id}.json"
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(config), f, indent=2, ensure_ascii=False)
        
        return config
    
    def link_result(self, config: ExperimentConfig, result_path: Path) -> None:
        """Link result file to experiment config."""
        link_path = self.results_dir / f"{config.experiment_id}_result.json"
        if result_path.exists():
            import shutil
            shutil.copy(result_path, link_path)


def generate_ablation_configs(
    base_config: Dict[str, Any],
    components: List[AblationComponent]
) -> List[Dict[str, Any]]:
    """
    Generate configurations for ablation study.
    
    Creates 2^n configurations (n = number of components) by enabling/disabling each.
    """
    n = len(components)
    configs = []
    
    # Generate all combinations
    for i in range(2 ** n):
        config = base_config.copy()
        config["ablation"] = {}
        
        for j, component in enumerate(components):
            enabled = bool(i & (1 << j))
            config["ablation"][component.name] = enabled
            config["ablation"][f"{component.name}_description"] = component.description
        
        configs.append(config)
    
    return configs


def hyperparameter_sensitivity_analysis(
    base_config: Dict[str, Any],
    param_name: str,
    param_values: List[Any],
    metric_name: str,
    results: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Analyze sensitivity to a hyperparameter.
    
    Args:
        base_config: Base configuration
        param_name: Name of parameter to vary
        param_values: List of parameter values to test
        metric_name: Metric to analyze
        results: List of result dicts (one per param value)
    
    Returns:
        Sensitivity analysis results
    """
    if len(param_values) != len(results):
        raise ValueError("Number of param values must match number of results")
    
    # Extract metric values
    metric_values = []
    for result in results:
        # Navigate result structure to find metric
        # This is simplified - actual structure depends on evaluation format
        if metric_name in result:
            metric_values.append(result[metric_name])
        elif "overall" in result and metric_name in result["overall"]:
            metric_values.append(result["overall"][metric_name].get("mean", float("nan")))
        else:
            metric_values.append(float("nan"))
    
    metric_values = np.array(metric_values)
    valid_mask = np.isfinite(metric_values)
    
    if not np.any(valid_mask):
        return {
            "param_name": param_name,
            "error": "No valid metric values found",
        }
    
    # Calculate sensitivity metrics
    valid_values = metric_values[valid_mask]
    valid_params = [pv for pv, mask in zip(param_values, valid_mask) if mask]
    
    # Correlation
    if len(valid_params) > 1:
        try:
            correlation = np.corrcoef(valid_params, valid_values)[0, 1]
        except:
            correlation = float("nan")
    else:
        correlation = float("nan")
    
    # Range and variance
    metric_range = float(np.max(valid_values) - np.min(valid_values))
    metric_std = float(np.std(valid_values))
    metric_cv = float(metric_std / np.mean(valid_values)) if np.mean(valid_values) != 0 else float("nan")
    
    # Best and worst
    best_idx = np.argmin(valid_values)  # Assuming lower is better
    worst_idx = np.argmax(valid_values)
    
    return {
        "param_name": param_name,
        "param_values": param_values,
        "metric_name": metric_name,
        "metric_values": metric_values.tolist(),
        "correlation": float(correlation),
        "metric_range": metric_range,
        "metric_std": metric_std,
        "metric_cv": metric_cv,  # Coefficient of variation
        "best_param_value": valid_params[best_idx],
        "best_metric_value": float(valid_values[best_idx]),
        "worst_param_value": valid_params[worst_idx],
        "worst_metric_value": float(valid_values[worst_idx]),
        "sensitivity": "high" if metric_cv > 0.1 else "medium" if metric_cv > 0.05 else "low",
    }


def few_shot_learning_curve(
    train_sizes: List[int],
    results: List[Dict[str, Any]],
    metric_name: str = "R_rel_err"
) -> Dict[str, Any]:
    """
    Generate few-shot learning curve.
    
    Args:
        train_sizes: List of training set sizes
        results: List of evaluation results (one per train size)
        metric_name: Metric to plot
    
    Returns:
        Learning curve data
    """
    if len(train_sizes) != len(results):
        raise ValueError("Number of train sizes must match number of results")
    
    metric_values = []
    for result in results:
        # Extract metric (simplified)
        if "overall" in result and metric_name in result["overall"]:
            metric_data = result["overall"][metric_name]
            if isinstance(metric_data, dict):
                metric_values.append(metric_data.get("mean", float("nan")))
            else:
                metric_values.append(float(metric_data))
        else:
            metric_values.append(float("nan"))
    
    metric_values = np.array(metric_values)
    valid_mask = np.isfinite(metric_values)
    
    # Fit power law: metric = a * n^b + c (or exponential decay)
    curve_data = {
        "train_sizes": train_sizes,
        "metric_values": metric_values.tolist(),
        "metric_name": metric_name,
    }
    
    if np.sum(valid_mask) >= 3:
        valid_sizes = np.array([s for s, m in zip(train_sizes, valid_mask) if m])
        valid_metrics = metric_values[valid_mask]
        
        # Try exponential fit: metric = a * exp(-b * n) + c
        try:
            from scipy.optimize import curve_fit
            
            def exp_decay(n, a, b, c):
                return a * np.exp(-b * n) + c
            
            popt, _ = curve_fit(exp_decay, valid_sizes, valid_metrics, maxfev=10000)
            curve_data["fit_type"] = "exponential"
            curve_data["fit_params"] = {"a": float(popt[0]), "b": float(popt[1]), "c": float(popt[2])}
            
            # Predict for larger sizes
            predicted_sizes = np.linspace(min(valid_sizes), max(valid_sizes) * 2, 100)
            predicted_metrics = exp_decay(predicted_sizes, *popt)
            curve_data["predicted_sizes"] = predicted_sizes.tolist()
            curve_data["predicted_metrics"] = predicted_metrics.tolist()
        except:
            curve_data["fit_type"] = "none"
            curve_data["fit_error"] = "Could not fit curve"
    else:
        curve_data["fit_type"] = "none"
        curve_data["fit_error"] = "Insufficient valid data points"
    
    return curve_data


def k_fold_cross_validation(
    dataset_size: int,
    k: int = 5,
    shuffle: bool = True,
    random_seed: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generate K-fold cross-validation splits.
    
    Returns:
        List of (train_indices, val_indices) tuples
    """
    indices = np.arange(dataset_size)
    
    if shuffle:
        rng = np.random.RandomState(random_seed)
        rng.shuffle(indices)
    
    fold_size = dataset_size // k
    folds = []
    
    for i in range(k):
        val_start = i * fold_size
        val_end = (i + 1) * fold_size if i < k - 1 else dataset_size
        
        val_indices = indices[val_start:val_end]
        train_indices = np.concatenate([indices[:val_start], indices[val_end:]])
        
        folds.append((train_indices, val_indices))
    
    return folds


if __name__ == "__main__":
    # Example usage
    print("Experiment Design Tools - Example Usage")
    
    # Ablation study
    components = [
        AblationComponent("feature_extraction", True, "CNN feature extraction"),
        AblationComponent("attention", True, "Attention mechanism"),
        AblationComponent("physical_constraint", True, "Physical constraint loss"),
    ]
    base_config = {"method": "custom", "lr": 1e-4}
    ablation_configs = generate_ablation_configs(base_config, components)
    print(f"\nGenerated {len(ablation_configs)} ablation configurations")
    
    # K-fold CV
    folds = k_fold_cross_validation(1000, k=5)
    print(f"\nGenerated {len(folds)} CV folds")
    for i, (train_idx, val_idx) in enumerate(folds):
        print(f"  Fold {i+1}: train={len(train_idx)}, val={len(val_idx)}")
    
    # Experiment recorder
    recorder = ExperimentRecorder(Path("runs/experiments"))
    config = recorder.record_experiment(
        method_name="test_method",
        hyperparameters={"lr": 1e-4, "batch_size": 16},
        dataset_config={"dataset": "vis512_mini"},
        random_seed=42
    )
    print(f"\nRecorded experiment: {config.experiment_id}")

