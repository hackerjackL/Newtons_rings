"""
Point Spread Function (PSF) utilities for Newton's Rings simulation.

Supports:
- Gaussian PSF blur
- Airy disk PSF (physically accurate for circular apertures)

Author: Anonymous
License: MIT
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve


def airy_kernel(radius_px: int, first_zero_radius_px: float) -> np.ndarray:
    """
    Create an Airy disk PSF kernel (intensity), normalized to sum=1.

    Args:
        radius_px: Kernel radius in pixels (kernel size = 2*radius_px+1)
        first_zero_radius_px: Radius (px) of the first zero (controls width)
    """
    radius_px = int(max(1, radius_px))
    r0 = float(max(first_zero_radius_px, 1e-3))
    yy, xx = np.indices((2 * radius_px + 1, 2 * radius_px + 1), dtype=np.float64)
    cy = cx = float(radius_px)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    x = np.pi * rr / r0

    # j1(x)/x with safe handling at x=0
    # Using numpy's sinc-like trick isn't available for j1, so do piecewise.
    from scipy.special import j1  # local import to avoid heavy import at module load

    out = np.empty_like(x, dtype=np.float64)
    m0 = x < 1e-8
    out[m0] = 1.0
    xm = x[~m0]
    out[~m0] = (2.0 * j1(xm) / xm) ** 2

    s = float(np.sum(out))
    if s <= 0:
        out[:] = 0.0
        out[radius_px, radius_px] = 1.0
        return out
    return (out / s).astype(np.float64)


def apply_psf_blur(img01: np.ndarray, sigma_px: float, psf_model: str, airy_first_zero_px: float) -> np.ndarray:
    """
    Apply PSF blur without mixing color channels.

    Args:
        img01: (H,W) or (H,W,3) float in [0,1]
        sigma_px: Gaussian sigma if psf_model='gaussian'
        psf_model: 'gaussian' or 'airy'
        airy_first_zero_px: controls Airy width (first zero radius in px)
    """
    psf_model = str(psf_model or "gaussian").lower()
    if psf_model in ("gaussian", "gauss"):
        if sigma_px <= 0:
            return img01
        if img01.ndim == 2:
            return gaussian_filter(img01, sigma=float(sigma_px), mode="reflect")
        return gaussian_filter(img01, sigma=(float(sigma_px), float(sigma_px), 0.0), mode="reflect")

    if psf_model in ("airy", "airy_disk"):
        # Kernel radius ~ 3 * first_zero
        r = int(max(3, int(np.ceil(3.0 * float(airy_first_zero_px)))))
        k = airy_kernel(radius_px=r, first_zero_radius_px=float(airy_first_zero_px))
        if img01.ndim == 2:
            return fftconvolve(img01, k, mode="same").astype(np.float64)
        out = np.empty_like(img01, dtype=np.float64)
        for c in range(3):
            out[..., c] = fftconvolve(img01[..., c], k, mode="same")
        return out.astype(np.float64)

    # Unknown model → no blur
    return img01
