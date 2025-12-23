#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Learning Curves Visualization Tool

Generates learning curves from training history:
- Training/validation loss curves
- Training/validation metric curves
- Few-shot learning curves
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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

from tools.experiment_design import few_shot_learning_curve


def _setup_publication_style():
    """Configure matplotlib for publication quality."""
    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'serif',
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
    })
    sns.set_style("whitegrid")


def plot_training_curves(
    history: Dict[str, List[float]],
    output_path: Path,
    metrics: Optional[List[str]] = None
) -> None:
    """Plot training/validation curves."""
    if not HAS_VIS:
        print("[WARN] matplotlib not available")
        return
    
    _setup_publication_style()
    
    epochs = np.arange(1, len(history.get("train_loss", [])) + 1)
    
    if metrics is None:
        metrics = ["loss", "R_mae"]
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        train_key = f"train_{metric}"
        val_key = f"val_{metric}"
        
        if train_key in history:
            ax.plot(epochs, history[train_key], label="Train", linewidth=2, alpha=0.8)
        if val_key in history:
            ax.plot(epochs, history[val_key], label="Validation", linewidth=2, alpha=0.8)
        
        ax.set_xlabel("Epoch", fontweight="bold")
        ax.set_ylabel(metric.replace("_", " ").title(), fontweight="bold")
        ax.set_title(f"{metric.replace('_', ' ').title()} Curve", fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  [OK] Saved: {output_path.name}")


def plot_few_shot_curve(
    train_sizes: List[int],
    results: List[Dict[str, Any]],
    metric_name: str,
    output_path: Path
) -> None:
    """Plot few-shot learning curve."""
    if not HAS_VIS:
        print("[WARN] matplotlib not available")
        return
    
    _setup_publication_style()
    
    curve_data = few_shot_learning_curve(train_sizes, results, metric_name)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot actual data
    valid_mask = np.isfinite(curve_data["metric_values"])
    valid_sizes = [s for s, m in zip(train_sizes, valid_mask) if m]
    valid_metrics = [m for m, mask in zip(curve_data["metric_values"], valid_mask) if mask]
    
    ax.plot(valid_sizes, valid_metrics, 'o-', linewidth=2, markersize=8, 
           label="Observed", color='steelblue')
    
    # Plot fitted curve if available
    if curve_data.get("fit_type") == "exponential" and "predicted_sizes" in curve_data:
        ax.plot(curve_data["predicted_sizes"], curve_data["predicted_metrics"],
               '--', linewidth=1.5, alpha=0.7, label="Fitted", color='red')
    
    ax.set_xlabel("Training Set Size", fontweight="bold")
    ax.set_ylabel(metric_name.replace("_", " ").title(), fontweight="bold")
    ax.set_title(f"Few-Shot Learning Curve: {metric_name.replace('_', ' ').title()}", 
                fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  [OK] Saved: {output_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learning Curves Visualization")
    parser.add_argument("--history", type=str, help="Training history JSON file")
    parser.add_argument("--output", type=str, required=True, help="Output path")
    args = parser.parse_args()
    
    if args.history:
        with open(args.history, "r") as f:
            history = json.load(f)
        plot_training_curves(history, Path(args.output))

