"""
Load Per-Sample Errors for Statistical Analysis

Utility to load per-sample error data saved by benchmark/evaluate.py
and convert to format suitable for statistical analysis tools.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def load_per_sample_errors(
    errors_file: Path,
    metric: str = "R_rel_err",
    split: Optional[str] = None,
    domain_filter: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    """
    Load per-sample errors from JSONL file.
    
    Args:
        errors_file: Path to per-sample errors JSONL file
        metric: Metric name to extract (e.g., "R_rel_err", "center_px_err")
        split: Optional split filter (e.g., "test_iid")
        domain_filter: Optional domain filters (e.g., {"domain_light_family": "halogen"})
    
    Returns:
        Array of error values
    """
    errors = []
    
    if not errors_file.exists():
        raise FileNotFoundError(f"Per-sample errors file not found: {errors_file}")
    
    with errors_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
                
                # Apply filters
                if split and sample.get("split") != split:
                    continue
                
                if domain_filter:
                    skip = False
                    for key, value in domain_filter.items():
                        if sample.get(key) != value:
                            skip = True
                            break
                    if skip:
                        continue
                
                # Extract metric
                if metric in sample:
                    errors.append(float(sample[metric]))
            except Exception as e:
                print(f"Warning: Failed to parse line: {e}")
                continue
    
    return np.array(errors, dtype=np.float64)


def load_per_sample_errors_by_method(
    errors_files: Dict[str, Path],
    metric: str = "R_rel_err",
    split: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """
    Load per-sample errors for multiple methods.
    
    Args:
        errors_files: Dictionary mapping method name to errors file path
        metric: Metric name to extract
        split: Optional split filter
    
    Returns:
        Dictionary mapping method name to error array
    """
    result = {}
    for method_name, errors_file in errors_files.items():
        try:
            errors = load_per_sample_errors(errors_file, metric, split)
            result[method_name] = errors
        except Exception as e:
            print(f"Warning: Failed to load errors for {method_name}: {e}")
            result[method_name] = np.array([], dtype=np.float64)
    return result


def load_per_sample_errors_grouped(
    errors_file: Path,
    metric: str = "R_rel_err",
    group_by: str = "split",
) -> Dict[str, np.ndarray]:
    """
    Load per-sample errors grouped by a field.
    
    Args:
        errors_file: Path to per-sample errors JSONL file
        metric: Metric name to extract
        group_by: Field to group by (e.g., "split", "domain_light_family", "measurability_bin")
    
    Returns:
        Dictionary mapping group value to error array
    """
    grouped = {}
    
    if not errors_file.exists():
        raise FileNotFoundError(f"Per-sample errors file not found: {errors_file}")
    
    with errors_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
                
                if metric not in sample:
                    continue
                
                group_value = str(sample.get(group_by, "unknown"))
                if group_value not in grouped:
                    grouped[group_value] = []
                grouped[group_value].append(float(sample[metric]))
            except Exception as e:
                print(f"Warning: Failed to parse line: {e}")
                continue
    
    return {k: np.array(v, dtype=np.float64) for k, v in grouped.items()}

