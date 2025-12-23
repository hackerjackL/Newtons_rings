#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Computational Efficiency Analysis Tool

Analyzes and compares computational efficiency of baselines:
- Running time per sample
- Memory usage
- Throughput (samples/second)
- Performance vs efficiency trade-off

Design principles:
- Closed-loop: Input validation → Processing → Output → Verification
- Robustness: Error handling, missing data
- Publication-grade: Professional visualizations
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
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


@dataclass
class EfficiencyMetrics:
    """Computational efficiency metrics."""
    method_name: str
    avg_time_per_sample: float  # seconds
    total_time: float  # seconds
    peak_memory_mb: float  # MB
    throughput: float  # samples/second
    n_samples: int


def measure_method_efficiency(
    method,
    dataset_dir: Path,
    split: str,
    track: str = "srgb",
    n_samples: Optional[int] = None
) -> EfficiencyMetrics:
    """Measure efficiency of a baseline method."""
    from baselines.base import BaselineMethod
    from PIL import Image
    
    if not isinstance(method, BaselineMethod):
        raise ValueError("Method must implement BaselineMethod protocol")
    
    # Load labels
    labels_path = dataset_dir / "labels" / f"{split}.jsonl"
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels not found: {labels_path}")
    
    samples = []
    with labels_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if n_samples and i >= n_samples:
                break
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    
    if not samples:
        raise ValueError("No samples found")
    
    # Measure time and memory
    tracemalloc.start()
    start_time = time.time()
    
    for sample in samples:
        sp = sample["sim_params"]
        images = sample.get("images", {})
        img_rel = images.get(track) or sample.get("image", "")
        img_path = dataset_dir / img_rel
        
        if not img_path.exists():
            continue
        
        image = np.array(Image.open(img_path))
        
        method.predict_single(
            image=image,
            pixel_size_m=float(sp.get("pixel_size_m", 1e-5)),
            wavelength_m=float(sp.get("wavelength_m", 5.5e-7)),
            refractive_index=float(sp.get("refractive_index", 1.0)),
            index=int(sample["index"]),
        )
    
    end_time = time.time()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    total_time = end_time - start_time
    n_processed = len(samples)
    avg_time = total_time / n_processed if n_processed > 0 else 0.0
    throughput = n_processed / total_time if total_time > 0 else 0.0
    peak_memory_mb = peak / (1024 * 1024)  # Convert to MB
    
    return EfficiencyMetrics(
        method_name=method.name,
        avg_time_per_sample=avg_time,
        total_time=total_time,
        peak_memory_mb=peak_memory_mb,
        throughput=throughput,
        n_samples=n_processed,
    )


def compare_efficiency(
    methods: List[Any],
    dataset_dir: Path,
    split: str,
    track: str = "srgb",
    n_samples: Optional[int] = 100
) -> Dict[str, EfficiencyMetrics]:
    """Compare efficiency of multiple methods."""
    results = {}
    
    for method in methods:
        try:
            metrics = measure_method_efficiency(method, dataset_dir, split, track, n_samples)
            results[method.name] = metrics
            print(f"  [OK] {method.name}: {metrics.avg_time_per_sample*1000:.2f}ms/sample, "
                  f"{metrics.throughput:.2f} samples/s, {metrics.peak_memory_mb:.2f}MB peak")
        except Exception as e:
            print(f"  [ERROR] {method.name}: {e}")
    
    return results


def plot_efficiency_comparison(
    efficiency_results: Dict[str, EfficiencyMetrics],
    performance_results: Optional[Dict[str, float]] = None,
    output_path: Path
) -> None:
    """Plot efficiency comparison charts."""
    if not HAS_VIS:
        print("[WARN] matplotlib not available")
        return
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.size': 10,
        'figure.dpi': 300,
        'savefig.dpi': 300,
    })
    
    methods = list(efficiency_results.keys())
    times = [efficiency_results[m].avg_time_per_sample * 1000 for m in methods]  # ms
    memory = [efficiency_results[m].peak_memory_mb for m in methods]
    throughput = [efficiency_results[m].throughput for m in methods]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Time comparison
    axes[0].bar(methods, times, alpha=0.7, color='steelblue')
    axes[0].set_ylabel("Time per Sample (ms)", fontweight="bold")
    axes[0].set_title("Computational Time", fontweight="bold")
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Memory comparison
    axes[1].bar(methods, memory, alpha=0.7, color='orange')
    axes[1].set_ylabel("Peak Memory (MB)", fontweight="bold")
    axes[1].set_title("Memory Usage", fontweight="bold")
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # Throughput comparison
    axes[2].bar(methods, throughput, alpha=0.7, color='green')
    axes[2].set_ylabel("Throughput (samples/s)", fontweight="bold")
    axes[2].set_title("Throughput", fontweight="bold")
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  [OK] Saved: {output_path.name}")
    
    # Performance vs efficiency trade-off
    if performance_results:
        fig, ax = plt.subplots(figsize=(8, 6))
        
        x = [efficiency_results[m].avg_time_per_sample * 1000 for m in methods]
        y = [performance_results.get(m, float("nan")) for m in methods]
        
        valid_mask = np.isfinite(y)
        if np.any(valid_mask):
            ax.scatter([x[i] for i, m in enumerate(valid_mask) if m],
                      [y[i] for i, m in enumerate(valid_mask) if m],
                      s=100, alpha=0.7)
            
            for i, method in enumerate(methods):
                if valid_mask[i]:
                    ax.annotate(method, (x[i], y[i]), fontsize=8)
            
            ax.set_xlabel("Time per Sample (ms)", fontweight="bold")
            ax.set_ylabel("Performance (lower is better)", fontweight="bold")
            ax.set_title("Performance vs Efficiency Trade-off", fontweight="bold")
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            tradeoff_path = output_path.parent / f"{output_path.stem}_tradeoff.png"
            plt.savefig(tradeoff_path)
            plt.close()
            print(f"  [OK] Saved trade-off plot: {tradeoff_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Efficiency Analysis Tool")
    parser.add_argument("--methods", type=str, nargs="+", required=True)
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--track", type=str, default="srgb")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()
    
    # This would need to load actual method instances
    # For now, just demonstrate the interface
    print("Efficiency Analysis Tool")
    print("Note: Requires method instances to be passed")

