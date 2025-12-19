"""
Imaging utilities for Newton's Rings simulation.

Contains low-level imaging helper functions:
- Coordinate grid generation
- Illumination gradient and vignetting
- Occlusion (dust/defect simulation)
- Clip/normalization utilities

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def safe_clip01(x: np.ndarray) -> np.ndarray:
    """Clip array values to [0, 1] range."""
    return np.clip(x, 0.0, 1.0)


def make_grid(
    h: int,
    w: int,
    pixel_size_m: float,
    center_xy_px: Tuple[float, float]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create coordinate grids for simulation.
    
    Returns:
        xx: x-coordinates in pixels
        yy: y-coordinates in pixels
        dx_m: x-offset from center in meters
        dy_m: y-offset from center in meters
        r_m: radial distance from center in meters
    """
    yy, xx = np.indices((h, w), dtype=np.float64)
    cx, cy = center_xy_px
    dx_m = (xx - cx) * pixel_size_m
    dy_m = (yy - cy) * pixel_size_m
    r_m = np.sqrt(dx_m * dx_m + dy_m * dy_m)
    return xx, yy, dx_m, dy_m, r_m


def apply_illumination(
    img: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    vignetting_strength: float,
    gx: float,
    gy: float,
    radial: float,
) -> np.ndarray:
    """
    Apply illumination non-uniformity and vignetting.
    
    Models:
    - Linear gradient: 1 + gx·x + gy·y
    - Radial gradient: radial·r²
    - Vignetting: 1 - vignetting_strength·r²
    """
    if img.ndim == 2:
        h, w = img.shape
    else:
        h, w = img.shape[:2]
    # Normalized coordinates [-1, 1]
    x = (xx / max(w - 1, 1)) * 2.0 - 1.0
    y = (yy / max(h - 1, 1)) * 2.0 - 1.0
    r2 = x * x + y * y

    # Illumination gradient (linear + radial)
    grad = 1.0 + gx * x + gy * y + radial * r2
    grad = np.clip(grad, 0.2, 2.5)

    # Vignetting (radial falloff)
    vign = 1.0 - vignetting_strength * r2
    vign = np.clip(vign, 0.0, 1.0)

    scale = (grad * vign).astype(np.float64)
    if img.ndim == 2:
        return img * scale
    return img * scale[..., None]


def apply_occlusion(
    img: np.ndarray,
    rng: np.random.Generator,
    probability: float,
    num_blobs_min: int,
    num_blobs_max: int,
    radius_px_min: int,
    radius_px_max: int,
) -> np.ndarray:
    """
    Apply random circular occlusions (simulating dust/defects).
    
    Each blob attenuates intensity by a random factor (0.2-0.8).
    """
    if rng.random() >= probability:
        return img
    
    if img.ndim == 2:
        h, w = img.shape
    else:
        h, w = img.shape[:2]
    n_blobs = int(rng.integers(num_blobs_min, num_blobs_max + 1))
    yy, xx = np.indices((h, w))
    mask = np.ones((h, w), dtype=np.float64)
    
    for _ in range(n_blobs):
        cx = float(rng.uniform(0, w - 1))
        cy = float(rng.uniform(0, h - 1))
        rr = float(rng.integers(radius_px_min, radius_px_max + 1))
        blob = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rr * rr
        alpha = float(rng.uniform(0.2, 0.8))
        mask[blob] *= alpha
    
    if img.ndim == 2:
        return img * mask
    return img * mask[..., None]


def to_uint(img01: np.ndarray, bit_depth: int, gamma: float) -> np.ndarray:
    """
    Convert [0,1] float image to unsigned integer.
    
    Applies gamma correction if gamma != 1.0.
    """
    img01 = safe_clip01(img01)
    if gamma is not None and float(gamma) != 1.0:
        g = float(gamma)
        img01 = np.power(img01, 1.0 / g)
    levels = int(2**bit_depth - 1)
    out = (img01 * levels + 0.5)
    return out.astype(np.uint16 if bit_depth > 8 else np.uint8)
