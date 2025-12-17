"""
Parameter Sampling Module for Newton's Rings Data Generation

Supports:
- Sobol quasi-random sequences (low-discrepancy for better coverage)
- Uniform random sampling

The sampling module flattens hierarchical YAML configurations into
continuous parameter ranges and handles structured meta-parameters separately.

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

try:
    from scipy.stats import qmc
except Exception:  # pragma: no cover
    qmc = None


@dataclass(frozen=True)
class RangeF:
    """Continuous parameter range [min, max]."""
    min: float
    max: float

    def sample(self, u: np.ndarray) -> np.ndarray:
        """Map uniform [0,1] samples to [min, max]."""
        return self.min + (self.max - self.min) * u


def _flatten_ranges(param_cfg: Dict) -> Tuple[Dict[str, RangeF], Dict[str, Dict]]:
    """
    Flatten hierarchical YAML params into continuous ranges and meta-parameters.
    
    Continuous parameters (with min/max structure) are returned as RangeF objects.
    Structured parameters (e.g., occlusion with probability/num_blobs) are
    returned as meta-parameters for special handling.
    
    Example:
        illumination_gradient.gx.min/max -> key="illumination_gradient.gx"
    
    Returns:
        ranges: Dict mapping flattened keys to RangeF objects
        meta: Dict of structured/discrete parameters
    """
    ranges: Dict[str, RangeF] = {}
    meta: Dict[str, Dict] = {}

    def rec(prefix: str, node: Dict):
        # Occlusion is a structured parameter block: keep as meta, not continuous
        if prefix == "occlusion":
            meta[prefix] = node
            return
        if prefix.startswith("occlusion."):
            return
        
        # Check if this is a min/max range definition
        if isinstance(node, dict) and "min" in node and "max" in node and len(node.keys()) == 2:
            ranges[prefix] = RangeF(float(node["min"]), float(node["max"]))
            return
        
        # Recursively process nested dictionaries
        if isinstance(node, dict):
            # Non-range dicts go to meta (e.g., occlusion.probability)
            if prefix and ("min" not in node or "max" not in node):
                meta[prefix] = node
            for k, v in node.items():
                if isinstance(v, dict):
                    rec(f"{prefix}.{k}" if prefix else k, v)

    rec("", param_cfg)
    return ranges, meta


def sample_params(
    n: int,
    method: str,
    seed: int,
    param_cfg: Dict,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:
    """
    Sample n parameter sets from the configuration.
    
    Args:
        n: Number of samples to generate
        method: Sampling method ("sobol" or "random")
        seed: Random seed for reproducibility
        param_cfg: Parameter configuration with min/max ranges
    
    Returns:
        flat_params: Dict mapping parameter keys to arrays of shape (n,)
        meta: Dict of structured meta-parameters
    
    Notes:
        - Sobol sequences provide better coverage than random sampling
        - Sobol requires n to be a power of 2 for optimal properties;
          we generate 2^ceil(log2(n)) samples and truncate to n
    """
    ranges, meta = _flatten_ranges(param_cfg)
    keys = sorted(ranges.keys())
    d = len(keys)
    
    if d == 0:
        raise ValueError("No {min, max} range fields found in params configuration.")

    rng = np.random.default_rng(seed)

    if method.lower() == "sobol":
        if qmc is None:
            raise RuntimeError(
                "sampling.method=sobol selected, but scipy.stats.qmc is unavailable. "
                "Please install SciPy."
            )
        # Sobol sequences have optimal balance properties when n = 2^m
        # Generate 2^ceil(log2(n)) samples and truncate to avoid warnings
        engine = qmc.Sobol(d=d, scramble=True, seed=seed)
        m = int(np.ceil(np.log2(max(n, 1))))
        u_full = engine.random_base2(m=m)
        u = u_full[:n]
    elif method.lower() == "random":
        u = rng.random(size=(n, d))
    else:
        raise ValueError(f"Unknown sampling.method={method} (supported: sobol, random)")

    # Map uniform samples to parameter ranges
    flat_params: Dict[str, np.ndarray] = {}
    for j, k in enumerate(keys):
        flat_params[k] = ranges[k].sample(u[:, j]).astype(np.float64)

    return flat_params, meta
