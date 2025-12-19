"""
Bayer CFA (Color Filter Array) and demosaicing utilities.

Supports:
- RGGB, BGGR, GRBG, GBRG Bayer patterns
- RGB to Bayer mosaic conversion
- Bilinear demosaicing (intentionally simple for benchmark realism)

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import fftconvolve


def bayer_mask(pattern: str, h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create boolean masks for an RGGB-like Bayer pattern.

    Returns:
        (mask_r, mask_g, mask_b) each shape (H,W)
    """
    pat = str(pattern or "RGGB").upper()
    if pat not in ("RGGB", "BGGR", "GRBG", "GBRG"):
        pat = "RGGB"
    yy, xx = np.indices((h, w))
    y0 = (yy % 2).astype(np.int32)
    x0 = (xx % 2).astype(np.int32)

    # Map 2x2 positions to channels
    # RGGB: [R G; G B]
    if pat == "RGGB":
        r = (y0 == 0) & (x0 == 0)
        g = ((y0 == 0) & (x0 == 1)) | ((y0 == 1) & (x0 == 0))
        b = (y0 == 1) & (x0 == 1)
    elif pat == "BGGR":
        b = (y0 == 0) & (x0 == 0)
        g = ((y0 == 0) & (x0 == 1)) | ((y0 == 1) & (x0 == 0))
        r = (y0 == 1) & (x0 == 1)
    elif pat == "GRBG":
        g = ((y0 == 0) & (x0 == 0)) | ((y0 == 1) & (x0 == 1))
        r = (y0 == 0) & (x0 == 1)
        b = (y0 == 1) & (x0 == 0)
    else:  # GBRG
        g = ((y0 == 0) & (x0 == 0)) | ((y0 == 1) & (x0 == 1))
        b = (y0 == 0) & (x0 == 1)
        r = (y0 == 1) & (x0 == 0)

    return r, g, b


def rgb_to_bayer_mosaic(rgb01: np.ndarray, pattern: str) -> np.ndarray:
    """Convert (H,W,3) RGB to (H,W) Bayer mosaic (single plane)."""
    h, w, _ = rgb01.shape
    mr, mg, mb = bayer_mask(pattern, h, w)
    mos = np.zeros((h, w), dtype=np.float64)
    mos[mr] = rgb01[..., 0][mr]
    mos[mg] = rgb01[..., 1][mg]
    mos[mb] = rgb01[..., 2][mb]
    return mos


def demosaic_bilinear(mosaic01: np.ndarray, pattern: str) -> np.ndarray:
    """
    Very fast bilinear demosaicing for Bayer mosaic.

    This is intentionally simple (benchmark baseline ISP). It creates realistic
    color artifacts that matter for robustness.
    """
    h, w = mosaic01.shape
    mr, mg, mb = bayer_mask(pattern, h, w)

    r = np.zeros((h, w), dtype=np.float64)
    g = np.zeros((h, w), dtype=np.float64)
    b = np.zeros((h, w), dtype=np.float64)
    r[mr] = mosaic01[mr]
    g[mg] = mosaic01[mg]
    b[mb] = mosaic01[mb]

    # Simple interpolation by normalized box blur of known samples
    k = np.array([[0.25, 0.5, 0.25],
                  [0.5,  1.0, 0.5 ],
                  [0.25, 0.5, 0.25]], dtype=np.float64)

    def _interp(chan: np.ndarray, mask: np.ndarray) -> np.ndarray:
        num = fftconvolve(chan, k, mode="same")
        den = fftconvolve(mask.astype(np.float64), k, mode="same")
        return num / np.maximum(den, 1e-12)

    r = _interp(r, mr)
    g = _interp(g, mg)
    b = _interp(b, mb)
    return np.stack([r, g, b], axis=-1).astype(np.float64)
