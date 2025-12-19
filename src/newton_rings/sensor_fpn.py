"""
Sensor fixed pattern noise (FPN) utilities: PRNU / DSNU.

Benchmark-grade design:
- Instance-level: one camera_instance_id corresponds to fixed PRNU/DSNU patterns.
- Reproducible: patterns are generated from a base seed + instance_id.
- Safe: can be enabled/disabled per split to create instance-disjoint tests.

We implement simple stationary Gaussian random fields with optional low-frequency
structure (via Gaussian blur). This captures the key effect for robustness
benchmarking without overfitting to a proprietary sensor model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class FPNPattern:
    """PRNU (multiplicative) and DSNU (additive) patterns."""

    prnu: np.ndarray  # (H,W) or (H,W,3), mean ~ 0
    dsnu: np.ndarray  # (H,W) or (H,W,3), mean ~ 0


def _rand_field(
    rng: np.random.Generator,
    shape: Tuple[int, ...],
    sigma: float,
    blur_sigma_px: float,
) -> np.ndarray:
    x = rng.normal(loc=0.0, scale=float(sigma), size=shape).astype(np.float64)
    if blur_sigma_px and float(blur_sigma_px) > 0:
        if x.ndim == 2:
            x = gaussian_filter(x, sigma=float(blur_sigma_px), mode="reflect")
        elif x.ndim == 3:
            x = gaussian_filter(x, sigma=(float(blur_sigma_px), float(blur_sigma_px), 0.0), mode="reflect")
    x = x - float(np.mean(x))
    return x.astype(np.float64)


def make_fpn(
    base_seed: int,
    instance_id: int,
    h: int,
    w: int,
    channels: int = 1,
    prnu_sigma: float = 0.01,
    dsnu_sigma: float = 0.002,
    blur_sigma_px: float = 8.0,
) -> FPNPattern:
    """
    Generate reproducible PRNU/DSNU patterns for a camera instance.

    Args:
        base_seed: Global seed
        instance_id: Camera instance identifier
        h, w: Spatial size
        channels: 1 for mosaic plane, 3 for RGB plane
        prnu_sigma: Multiplicative noise std (typical ~0.2–2%)
        dsnu_sigma: Additive offset std in normalized intensity units
        blur_sigma_px: Low-frequency structure strength (px); 0 disables
    """
    seed = int(base_seed) + 1000003 * int(instance_id) + 97
    rng = np.random.default_rng(seed)
    shape = (h, w) if int(channels) == 1 else (h, w, int(channels))
    prnu = _rand_field(rng, shape=shape, sigma=float(prnu_sigma), blur_sigma_px=float(blur_sigma_px))
    dsnu = _rand_field(rng, shape=shape, sigma=float(dsnu_sigma), blur_sigma_px=float(blur_sigma_px))
    return FPNPattern(prnu=prnu, dsnu=dsnu)


def apply_fpn(img01: np.ndarray, fpn: Optional[FPNPattern]) -> np.ndarray:
    """Apply PRNU (multiplicative) and DSNU (additive) to a normalized image."""
    if fpn is None:
        return img01
    x = img01.astype(np.float64, copy=False)
    return (x * (1.0 + fpn.prnu) + fpn.dsnu).astype(np.float64)


