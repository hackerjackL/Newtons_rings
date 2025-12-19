"""
Spectral integration utilities for white light simulation.

Contains:
- Gaussian spectrum weights calculation
- Wavelength sampling for spectral integration

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def gaussian_spectrum_weights(
    wavelengths_m: np.ndarray,
    center_m: float,
    fwhm_m: float
) -> np.ndarray:
    """
    Compute Gaussian spectral weights for white light simulation.
    
    FWHM to sigma: σ = FWHM / (2√(2ln2))
    
    Args:
        wavelengths_m: Wavelength array (meters)
        center_m: Center wavelength (meters)
        fwhm_m: Full width at half maximum (meters)
    
    Returns:
        Normalized Gaussian weights
    """
    sigma = float(fwhm_m) / (2.0 * np.sqrt(2.0 * np.log(2.0)) + 1e-12)
    sigma = max(sigma, 1e-12)
    w = np.exp(-0.5 * ((wavelengths_m - float(center_m)) / sigma) ** 2)
    s = float(np.sum(w))
    if s <= 0:
        return np.ones_like(wavelengths_m, dtype=np.float64) / max(len(wavelengths_m), 1)
    return (w / s).astype(np.float64)


def spectral_grid(
    center_m: float,
    fwhm_m: float,
    num: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate wavelength samples and weights for spectral integration.
    
    Samples uniformly within center ± 3σ range.
    
    Args:
        center_m: Center wavelength (meters)
        fwhm_m: Full width at half maximum (meters)
        num: Number of wavelength samples
    
    Returns:
        wavelengths: Array of wavelength samples (meters)
        weights: Normalized Gaussian weights
    """
    num = int(max(3, num))
    sigma = float(fwhm_m) / (2.0 * np.sqrt(2.0 * np.log(2.0)) + 1e-12)
    sigma = max(sigma, 1e-12)
    lo = float(center_m) - 3.0 * sigma
    hi = float(center_m) + 3.0 * sigma
    wavelengths = np.linspace(lo, hi, num=num, dtype=np.float64)
    weights = gaussian_spectrum_weights(wavelengths, center_m=center_m, fwhm_m=fwhm_m)
    return wavelengths, weights
