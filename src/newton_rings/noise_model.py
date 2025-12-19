"""
Camera noise model for Newton's Rings simulation.

Implements realistic sensor noise:
- Poisson shot noise (signal-dependent)
- Gaussian read noise (signal-independent)
- Dark current offset
- Saturation clipping
- Sensor physics chain with electron-to-DN conversion

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Union

import numpy as np


def safe_clip01(x: np.ndarray) -> np.ndarray:
    """Clip array values to [0, 1] range."""
    return np.clip(x, 0.0, 1.0)


def apply_camera_noise(
    img01: np.ndarray,
    rng: np.random.Generator,
    photons_per_pixel: Union[float, np.ndarray],
    read_noise_e: Union[float, np.ndarray],
    dark_offset: Union[float, np.ndarray],
    saturation_level: Union[float, np.ndarray],
) -> np.ndarray:
    """
    Apply realistic camera noise model.
    
    Pipeline:
    1. Dark current offset
    2. Saturation clipping
    3. Poisson shot noise (signal-dependent)
    4. Gaussian read noise (signal-independent)
    """
    img01 = safe_clip01(img01)

    # Broadcast scalars / (3,) arrays to image shape
    def _bcast(v: Union[float, np.ndarray]) -> np.ndarray:
        a = np.asarray(v, dtype=np.float64)
        if img01.ndim == 2:
            return np.broadcast_to(a, img01.shape).astype(np.float64)
        # RGB: accept scalar or (3,)
        if a.ndim == 0:
            return np.full(img01.shape, float(a), dtype=np.float64)
        if a.shape == (3,):
            return np.broadcast_to(a.reshape(1, 1, 3), img01.shape).astype(np.float64)
        return np.broadcast_to(a, img01.shape).astype(np.float64)

    # Dark current / bias offset
    img01 = safe_clip01(img01 + _bcast(dark_offset))

    # Saturation (full-well / ADC clipping)
    img01 = np.clip(img01, 0.0, _bcast(saturation_level))

    # Poisson shot noise
    ppp = _bcast(photons_per_pixel)
    lam = img01 * ppp
    lam = np.clip(lam, 0.0, 1e9)
    shot = rng.poisson(lam=lam).astype(np.float64) / np.maximum(ppp, 1e-12)

    # Gaussian read noise
    rne = _bcast(read_noise_e)
    if float(np.max(rne)) > 0:
        noise_sigma = rne / np.maximum(ppp, 1e-12)
        shot = shot + rng.normal(loc=0.0, scale=noise_sigma, size=img01.shape)

    return safe_clip01(shot)


def apply_sensor_physics_dn(
    img01: np.ndarray,
    rng: np.random.Generator,
    exposure_e_at_1: float,
    read_noise_e: float,
    dark_offset_frac: float,
    full_well_e: float,
    saturation_level: float,
    gain_e_per_dn: float,
    black_level_dn: float,
    adc_bit_depth: int,
) -> np.ndarray:
    """
    Sensor physics chain producing raw DN (quantized).

    Pipeline (physically interpretable):
      linear img01 -> electrons -> shot noise -> read noise -> saturation -> DN -> black level -> ADC quantize

    Args:
        img01: normalized irradiance in [0,1]
        exposure_e_at_1: expected electrons when img01=1.0 (effective exposure)
        dark_offset_frac: additive offset as a fraction of saturation electrons
        full_well_e: full well capacity (electrons)
        gain_e_per_dn: conversion gain (e-/DN)
        black_level_dn: black level (DN)
        adc_bit_depth: ADC bits (e.g., 10/12/14/16)
    """
    img01 = safe_clip01(img01.astype(np.float64, copy=False))
    adc_bit_depth = int(np.clip(int(adc_bit_depth), 8, 16))
    max_dn = float((2**adc_bit_depth) - 1)

    gain = float(max(gain_e_per_dn, 1e-6))
    fw = float(max(full_well_e, 1.0))
    sat_e = fw * float(np.clip(saturation_level, 0.0, 1.0))
    sat_e = float(max(sat_e, 1.0))

    # Map normalized signal to electrons (effective exposure)
    exp_e = float(max(exposure_e_at_1, 1.0))
    e_mean = img01 * exp_e

    # Add dark/bias offset in electrons (fraction of saturation)
    e_mean = e_mean + float(np.clip(dark_offset_frac, 0.0, 1.0)) * sat_e
    e_mean = np.clip(e_mean, 0.0, sat_e)

    # Shot noise (Poisson in electrons)
    e_noisy = rng.poisson(lam=np.clip(e_mean, 0.0, 1e12)).astype(np.float64)

    # Read noise (Gaussian in electrons)
    rn = float(max(read_noise_e, 0.0))
    if rn > 0:
        e_noisy = e_noisy + rng.normal(loc=0.0, scale=rn, size=e_noisy.shape)

    # Saturation (full well)
    e_noisy = np.clip(e_noisy, 0.0, sat_e)

    # Convert to DN and add black level
    dn = e_noisy / gain + float(black_level_dn)

    # ADC quantize and clamp
    dn_q = np.clip(np.round(dn), 0.0, max_dn).astype(np.uint16)
    return dn_q
