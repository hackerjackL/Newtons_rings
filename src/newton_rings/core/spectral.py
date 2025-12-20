"""
Spectral integration utilities for white light simulation.

Contains:
- Gaussian spectrum weights calculation
- Wavelength sampling for spectral integration
- Temporal coherence length calculation (Wiener-Khinchin theorem)
- Fringe visibility decay for broadband sources

Physics Reference:
    For a light source with spectral power distribution S(λ), the temporal
    coherence function is the Fourier transform of S(ν) where ν = c/λ.
    
    For a Gaussian spectrum with FWHM Δλ centered at λ₀:
        Coherence length: Lc = (2ln2/π) × (λ₀²/Δλ)
        
    The fringe visibility decays as:
        V_eff(OPD) = V₀ × |γ(OPD)|
    
    where γ(OPD) is the complex degree of coherence.
    For Gaussian spectrum: |γ(OPD)| = exp(-½(OPD/Lc)²)

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Tuple, Dict, Any, Optional

import numpy as np


# =============================================================================
# Coherence Length and Visibility Decay (Paper-grade Physics)
# =============================================================================

def compute_coherence_length(
    wavelengths_m: np.ndarray,
    weights: np.ndarray,
) -> Dict[str, float]:
    """
    Compute temporal coherence length from spectral distribution.
    
    Uses the second-moment definition for arbitrary spectra:
        σ_λ = √(∫ w(λ)(λ - λ̄)² dλ)
        Lc ≈ λ̄² / (2π σ_λ)
    
    For Gaussian spectrum, this is equivalent to:
        Lc = (2ln2/π) × (λ₀²/Δλ_FWHM)
    
    Args:
        wavelengths_m: Wavelength array (meters)
        weights: Normalized spectral weights (sum to 1)
    
    Returns:
        Dict containing:
            - center_m: Effective center wavelength (weighted mean)
            - sigma_lambda_m: Spectral standard deviation
            - coherence_length_m: Temporal coherence length
            - fwhm_effective_m: Effective FWHM (derived from sigma)
    """
    wl = np.asarray(wavelengths_m, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    
    # Normalize weights
    w_sum = float(np.sum(w))
    if w_sum <= 0 or wl.size == 0:
        # Fallback for monochromatic
        lam0 = float(wl[0]) if wl.size > 0 else 550e-9
        return {
            "center_m": lam0,
            "sigma_lambda_m": 0.0,
            "coherence_length_m": float("inf"),
            "fwhm_effective_m": 0.0,
        }
    w = w / w_sum
    
    # Weighted mean wavelength
    lam_mean = float(np.sum(w * wl))
    
    # Weighted variance
    var_lambda = float(np.sum(w * (wl - lam_mean) ** 2))
    sigma_lambda = np.sqrt(max(var_lambda, 0.0))
    
    # Coherence length (second-moment formula)
    # For arbitrary spectrum: Lc ≈ λ²/(2π σ_λ)
    # This is consistent with Wiener-Khinchin theorem
    if sigma_lambda > 1e-15:
        Lc = (lam_mean ** 2) / (2.0 * np.pi * sigma_lambda)
    else:
        Lc = float("inf")  # Monochromatic limit
    
    # Effective FWHM from sigma (Gaussian assumption for reference)
    # FWHM = 2√(2ln2) × σ ≈ 2.355 × σ
    fwhm_eff = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma_lambda
    
    return {
        "center_m": lam_mean,
        "sigma_lambda_m": sigma_lambda,
        "coherence_length_m": float(Lc),
        "fwhm_effective_m": fwhm_eff,
    }


def coherence_decay_factor(
    opd_m: np.ndarray,
    coherence_length_m: float,
    decay_model: str = "gaussian",
) -> np.ndarray:
    """
    Compute fringe visibility decay factor due to finite coherence.
    
    Physics:
        For Gaussian spectrum: |γ(OPD)| = exp(-½(OPD/Lc)²)
        For Lorentzian spectrum: |γ(OPD)| = exp(-|OPD|/Lc)
    
    Args:
        opd_m: Optical path difference array (meters)
        coherence_length_m: Temporal coherence length (meters)
        decay_model: "gaussian" or "lorentzian"
    
    Returns:
        Visibility decay factor in [0, 1]
    """
    opd = np.asarray(opd_m, dtype=np.float64)
    Lc = float(coherence_length_m)
    
    if Lc <= 0 or not np.isfinite(Lc):
        # Infinite coherence length -> no decay
        return np.ones_like(opd, dtype=np.float64)
    
    if Lc > 1e6:  # Effectively monochromatic
        return np.ones_like(opd, dtype=np.float64)
    
    if decay_model.lower() in ("gaussian", "gauss"):
        # Gaussian spectrum -> Gaussian decay
        gamma = np.exp(-0.5 * (opd / Lc) ** 2)
    elif decay_model.lower() in ("lorentzian", "lorentz", "cauchy"):
        # Lorentzian spectrum -> Exponential decay
        gamma = np.exp(-np.abs(opd) / Lc)
    else:
        # Default to Gaussian
        gamma = np.exp(-0.5 * (opd / Lc) ** 2)
    
    return np.clip(gamma, 0.0, 1.0).astype(np.float64)


def broadband_interference_intensity(
    phase_coeff: np.ndarray,
    wavelengths_m: np.ndarray,
    weights: np.ndarray,
    phi0: float = 0.0,
    visibility: float = 1.0,
    base: float = 0.0,
    contrast: float = 1.0,
    use_coherence_decay: bool = True,
    decay_model: str = "gaussian",
    refractive_index: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute interference intensity with proper broadband physics.
    
    This implements **incoherent intensity superposition** with optional
    coherence-based visibility decay, following Wiener-Khinchin theorem.
    
    Physics Model:
        I(r) = Σᵢ wᵢ × [base + contrast × (0.5 + 0.5 × V × γ(OPD) × cos(φᵢ))]
        
        where:
        - wᵢ: spectral weight at wavelength λᵢ
        - φᵢ = phase_coeff / λᵢ + φ₀
        - OPD = phase_coeff × λ_eff / (2πn) (optical path difference)
        - γ(OPD): coherence decay factor
    
    Args:
        phase_coeff: Pre-computed 4πnt array (H, W)
        wavelengths_m: Wavelength samples (N,)
        weights: Normalized spectral weights (N,)
        phi0: Phase offset
        visibility: Fringe visibility V
        base: Intensity baseline
        contrast: Intensity contrast
        use_coherence_decay: Whether to apply coherence-based visibility decay
        decay_model: "gaussian" or "lorentzian"
        refractive_index: n for OPD calculation
    
    Returns:
        I: Intensity array (H, W) in [0, 1]
        meta: Dict with coherence diagnostics
    """
    wl = np.asarray(wavelengths_m, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    
    # Normalize weights
    w_sum = float(np.sum(w))
    if w_sum > 0:
        w = w / w_sum
    
    # Compute coherence properties
    coh_info = compute_coherence_length(wl, w)
    Lc = coh_info["coherence_length_m"]
    lam_eff = coh_info["center_m"]
    
    # Optical path difference: OPD = 2nt, and phase_coeff = 4πnt
    # So: OPD = phase_coeff × λ_eff / (2π)
    # More precisely: t = phase_coeff / (4πn), OPD = 2nt = phase_coeff / (2π) × (λ_eff factor)
    # Actually phase_coeff = 4πn×t, so t = phase_coeff/(4πn)
    # OPD = 2n×t = 2n × phase_coeff/(4πn) = phase_coeff/(2π)
    # But the phase at λ is phase_coeff/λ, so OPD in meters = phase_coeff/(2π) but we need
    # to be careful. Let's use: OPD = 2nt where t = phase_coeff/(4πn)
    
    # Simpler: for visibility decay, we need OPD in meters
    # phase_coeff = 4πnt/λ × λ = 4πnt (it's dimensionless × λ)
    # Wait, looking at the code: phase_coeff = (4.0 * np.pi * n) * t
    # and then phi_i = phase_coeff / lam_i + phi0
    # So phase_coeff has units of meters (4πn × t, where t is in meters)
    # Therefore OPD = 2nt = phase_coeff / (2π)
    
    opd_m = np.abs(phase_coeff) / (2.0 * np.pi)
    
    # Coherence decay factor
    if use_coherence_decay and np.isfinite(Lc) and Lc > 0:
        gamma = coherence_decay_factor(opd_m, Lc, decay_model=decay_model)
    else:
        gamma = np.ones_like(phase_coeff, dtype=np.float64)
    
    # Incoherent intensity superposition
    # I = base + contrast × 0.5 (DC term)
    # + contrast × 0.5 × V × γ × Σᵢ wᵢ cos(φᵢ)
    
    I_dc = base + contrast * 0.5
    
    # Sum of weighted cosines
    cos_sum = np.zeros_like(phase_coeff, dtype=np.float64)
    for lam_i, wi in zip(wl, w):
        if lam_i > 1e-12:
            phi_i = phase_coeff / lam_i + phi0
            cos_sum += wi * np.cos(phi_i)
    
    # Final intensity with coherence decay
    I = I_dc + contrast * 0.5 * visibility * gamma * cos_sum
    
    # Clip to valid range
    I = np.clip(I, 0.0, 1.0)
    
    meta = {
        "coherence_length_m": Lc,
        "center_wavelength_m": lam_eff,
        "fwhm_effective_m": coh_info["fwhm_effective_m"],
        "sigma_lambda_m": coh_info["sigma_lambda_m"],
        "decay_model": decay_model,
        "use_coherence_decay": use_coherence_decay,
        "visibility_effective_center": float(visibility * gamma.flat[len(gamma.flat)//2]) if gamma.size > 0 else visibility,
    }
    
    return I.astype(np.float64), meta


def broadband_interference_rgb(
    phase_coeff: np.ndarray,
    wavelengths_m: np.ndarray,
    weights_rgb: np.ndarray,
    phi0: float = 0.0,
    visibility: float = 1.0,
    base: float = 0.0,
    contrast: float = 1.0,
    use_coherence_decay: bool = True,
    decay_model: str = "gaussian",
    refractive_index: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute RGB interference intensity with proper broadband physics.
    
    Each color channel is computed independently with incoherent superposition
    and coherence-based visibility decay.
    
    Args:
        phase_coeff: Pre-computed 4πnt array (H, W)
        wavelengths_m: Wavelength samples (N,)
        weights_rgb: RGB-weighted spectral weights (3, N) - Q × S(λ)
        phi0: Phase offset
        visibility: Fringe visibility V
        base: Intensity baseline
        contrast: Intensity contrast
        use_coherence_decay: Whether to apply coherence-based visibility decay
        decay_model: "gaussian" or "lorentzian"
        refractive_index: n for OPD calculation
    
    Returns:
        I_rgb: Intensity array (H, W, 3) in [0, 1]
        meta: Dict with coherence diagnostics
    """
    wl = np.asarray(wavelengths_m, dtype=np.float64).ravel()
    w_rgb = np.asarray(weights_rgb, dtype=np.float64)  # (3, N)
    
    if w_rgb.ndim == 1:
        w_rgb = w_rgb.reshape(1, -1)
    
    h, w_img = phase_coeff.shape[:2]
    I_rgb = np.zeros((h, w_img, 3), dtype=np.float64)
    
    # Compute overall coherence from total spectrum
    w_total = np.sum(w_rgb, axis=0)
    w_total_sum = float(np.sum(w_total))
    if w_total_sum > 0:
        w_total = w_total / w_total_sum
    
    coh_info = compute_coherence_length(wl, w_total)
    Lc = coh_info["coherence_length_m"]
    
    # OPD calculation
    opd_m = np.abs(phase_coeff) / (2.0 * np.pi)
    
    # Coherence decay factor (same for all channels, based on overall spectrum)
    if use_coherence_decay and np.isfinite(Lc) and Lc > 0:
        gamma = coherence_decay_factor(opd_m, Lc, decay_model=decay_model)
    else:
        gamma = np.ones_like(phase_coeff, dtype=np.float64)
    
    # Process each color channel
    for c in range(3):
        w_c = w_rgb[c, :]
        w_c_sum = float(np.sum(w_c))
        
        if w_c_sum <= 0:
            I_rgb[:, :, c] = base + contrast * 0.5
            continue
        
        w_c_norm = w_c / w_c_sum
        
        # Incoherent intensity superposition for this channel
        cos_sum = np.zeros_like(phase_coeff, dtype=np.float64)
        for i_lam, (lam_i, wi) in enumerate(zip(wl, w_c_norm)):
            if lam_i > 1e-12 and wi > 0:
                phi_i = phase_coeff / lam_i + phi0
                cos_sum += wi * np.cos(phi_i)
        
        # Channel intensity
        I_c = (base + contrast * 0.5) + contrast * 0.5 * visibility * gamma * cos_sum
        
        # Scale by channel gain (total response)
        g_c = w_c_sum / (w_total_sum + 1e-12)
        I_rgb[:, :, c] = I_c * g_c
    
    # Normalize by max channel gain
    g_max = float(np.max(np.sum(w_rgb, axis=1)))
    if g_max > 0:
        I_rgb = I_rgb / g_max
    
    I_rgb = np.clip(I_rgb, 0.0, 1.0)
    
    meta = {
        "coherence_length_m": Lc,
        "center_wavelength_m": coh_info["center_m"],
        "fwhm_effective_m": coh_info["fwhm_effective_m"],
        "sigma_lambda_m": coh_info["sigma_lambda_m"],
        "decay_model": decay_model,
        "use_coherence_decay": use_coherence_decay,
    }
    
    return I_rgb.astype(np.float64), meta


# =============================================================================
# Original Functions (Preserved for Compatibility)
# =============================================================================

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
