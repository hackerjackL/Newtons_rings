"""
Newton's Rings Simulator

Three-layer generation pipeline:
- L0: Ideal interference (thin-film thickness → phase → intensity)
- L1: Imaging chain (illumination gradient/vignetting + PSF blur)
- L2: Camera chain (Poisson-Gaussian noise + saturation/quantization + occlusion)

Physics model:
- Thin film thickness: t(r) = t₀ + r²/(2R)
- Phase difference: φ = (4πn/λ)t + φ₀
- Intensity: I = base + contrast × (0.5 + 0.5 × V × cos(φ))

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from newton_rings.camera_profiles import build_camera_response, get_camera_rgb_response
from newton_rings.isp import ISPConfig, linear_rgb_to_srgb_uint8
from newton_rings.light_sources import build_spd
from newton_rings.sensor_fpn import apply_fpn, make_fpn


@dataclass(frozen=True)
class ImageSpec:
    """Image specification for the simulator."""
    height: int
    width: int
    pixel_size_m: float    # Physical size per pixel (meters)
    bit_depth: int = 8     # Output bit depth (8 or 16)
    gamma: float = 1.0     # Gamma correction (1.0 = linear)


def _safe_clip01(x: np.ndarray) -> np.ndarray:
    """Clip array values to [0, 1] range."""
    return np.clip(x, 0.0, 1.0)


def _make_grid(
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


def _airy_kernel(radius_px: int, first_zero_radius_px: float) -> np.ndarray:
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


def _apply_psf_blur(img01: np.ndarray, sigma_px: float, psf_model: str, airy_first_zero_px: float) -> np.ndarray:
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
        k = _airy_kernel(radius_px=r, first_zero_radius_px=float(airy_first_zero_px))
        if img01.ndim == 2:
            return fftconvolve(img01, k, mode="same").astype(np.float64)
        out = np.empty_like(img01, dtype=np.float64)
        for c in range(3):
            out[..., c] = fftconvolve(img01[..., c], k, mode="same")
        return out.astype(np.float64)

    # Unknown model → no blur
    return img01


def _bayer_mask(pattern: str, h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def _rgb_to_bayer_mosaic(rgb01: np.ndarray, pattern: str) -> np.ndarray:
    """Convert (H,W,3) RGB to (H,W) Bayer mosaic (single plane)."""
    h, w, _ = rgb01.shape
    mr, mg, mb = _bayer_mask(pattern, h, w)
    mos = np.zeros((h, w), dtype=np.float64)
    mos[mr] = rgb01[..., 0][mr]
    mos[mg] = rgb01[..., 1][mg]
    mos[mb] = rgb01[..., 2][mb]
    return mos


def _demosaic_bilinear(mosaic01: np.ndarray, pattern: str) -> np.ndarray:
    """
    Very fast bilinear demosaicing for Bayer mosaic.

    This is intentionally simple (benchmark baseline ISP). It creates realistic
    color artifacts that matter for robustness.
    """
    h, w = mosaic01.shape
    mr, mg, mb = _bayer_mask(pattern, h, w)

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


def _apply_illumination(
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


def _apply_occlusion(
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


def _apply_camera_noise(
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
    img01 = _safe_clip01(img01)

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
    img01 = _safe_clip01(img01 + _bcast(dark_offset))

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

    return _safe_clip01(shot)


def _apply_sensor_physics_dn(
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
    img01 = _safe_clip01(img01.astype(np.float64, copy=False))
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


def _to_uint(img01: np.ndarray, bit_depth: int, gamma: float) -> np.ndarray:
    """
    Convert [0,1] float image to unsigned integer.
    
    Applies gamma correction if gamma != 1.0.
    """
    img01 = _safe_clip01(img01)
    if gamma is not None and float(gamma) != 1.0:
        g = float(gamma)
        img01 = np.power(img01, 1.0 / g)
    levels = int(2**bit_depth - 1)
    out = (img01 * levels + 0.5)
    return out.astype(np.uint16 if bit_depth > 8 else np.uint8)


def _gaussian_spectrum_weights(
    wavelengths_m: np.ndarray,
    center_m: float,
    fwhm_m: float
) -> np.ndarray:
    """
    Compute Gaussian spectral weights for white light simulation.
    
    FWHM to sigma: σ = FWHM / (2√(2ln2))
    """
    sigma = float(fwhm_m) / (2.0 * np.sqrt(2.0 * np.log(2.0)) + 1e-12)
    sigma = max(sigma, 1e-12)
    w = np.exp(-0.5 * ((wavelengths_m - float(center_m)) / sigma) ** 2)
    s = float(np.sum(w))
    if s <= 0:
        return np.ones_like(wavelengths_m, dtype=np.float64) / max(len(wavelengths_m), 1)
    return (w / s).astype(np.float64)


def _spectral_grid(
    center_m: float,
    fwhm_m: float,
    num: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate wavelength samples and weights for spectral integration.
    
    Samples uniformly within center ± 3σ range.
    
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
    weights = _gaussian_spectrum_weights(wavelengths, center_m=center_m, fwhm_m=fwhm_m)
    return wavelengths, weights


class NewtonRingsSimulator:
    """
    Newton's Rings image simulator with multi-layer degradation pipeline.
    
    Layers:
    - L0: Ideal thin-film interference pattern
    - L1: L0 + imaging effects (illumination, blur)
    - L2: L1 + camera effects (noise, saturation, occlusion)
    
    Light modes:
    - monochrome: Fixed single wavelength
    - narrowband: Single wavelength (randomly sampled per image)
    - white: Spectral integration over Gaussian-weighted wavelengths
    """

    def __init__(self, image: ImageSpec):
        self.image = image

    def render(
        self,
        params: Dict,
        rng: np.random.Generator,
        layer: str = "L2",
        return_maps: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Render a Newton's rings image.
        
        Args:
            params: Dictionary of physical and imaging parameters
            rng: NumPy random generator for reproducibility
            layer: Output layer ("L0", "L1", or "L2")
            return_maps: Whether to return intermediate maps (thickness, phase, ideal)
        
        Returns:
            img_uint: Rendered image as uint8/uint16
            maps: Dictionary of intermediate maps (if return_maps=True)
        """
        h, w = int(self.image.height), int(self.image.width)

        # Physical parameters
        light_mode = str(params.get("light_mode", "narrowband")).lower()
        wavelength_m = float(params["wavelength_m"])  # Reference wavelength
        n = float(params["refractive_index"])         # Refractive index
        R = float(params["curvature_radius_m"])       # Curvature radius
        t0 = float(params["t0_m"])                    # Initial thickness
        phi0 = float(params["phase_offset_rad"])      # Phase offset
        V = float(params["visibility"])               # Fringe visibility

        # Camera / output mode
        camera_mode = str(params.get("camera_mode", "gray")).lower()

        # Center position (pixels)
        cx = (w - 1) / 2.0 + float(params.get("center_dx_px", 0.0))
        cy = (h - 1) / 2.0 + float(params.get("center_dy_px", 0.0))

        xx, yy, dx_m, dy_m, r = _make_grid(h, w, float(self.image.pixel_size_m), (cx, cy))

        # Thin film thickness (paraxial approximation).
        # Baseline: t = t0 + r^2/(2R)
        # v2.0 realism knobs (optional):
        # - Astigmatism: Rx != Ry => elliptical fringes
        # - Tilt: linear thickness gradient => mild non-concentricity / asymmetry
        Rx = float(params.get("curvature_radius_x_m", R))
        Ry = float(params.get("curvature_radius_y_m", R))
        tilt_x = float(params.get("tilt_x", 0.0))  # thickness slope (m/m)
        tilt_y = float(params.get("tilt_y", 0.0))  # thickness slope (m/m)
        t = t0 + (dx_m * dx_m) / (2.0 * max(Rx, 1e-12)) + (dy_m * dy_m) / (2.0 * max(Ry, 1e-12)) + tilt_x * dx_m + tilt_y * dy_m
        phase_coeff = (4.0 * np.pi * n) * t  # (h,w), so phi = phase_coeff/λ + phi0

        # Intensity scaling parameters
        base = float(params.get("intensity_base", 0.0))
        contrast = float(params.get("intensity_contrast", 1.0))

        # Build wavelength samples + source weights (S(λ))
        if light_mode in ("white", "white_spectrum", "broadband"):
            center = float(params.get("white_center_wavelength_m", wavelength_m))
            fwhm = float(params.get("white_fwhm_m", 2.0e-7))
            num = int(params.get("white_num_samples", 21))
            wl, w_s = _spectral_grid(center_m=center, fwhm_m=fwhm, num=num)
            wl_ref = center
        else:
            wl = np.array([float(wavelength_m)], dtype=np.float64)
            w_s = np.array([1.0], dtype=np.float64)
            wl_ref = float(wavelength_m)

        # Ideal interference (L0) in either grayscale or RGB camera mode
        if camera_mode in ("rgb", "color", "colour"):
            profile = str(params.get("camera_rgb_profile", "generic_rgb_v1"))
            Q = get_camera_rgb_response(profile=profile, wavelengths_m=wl)  # (3,N)

            # No per-channel normalization: preserve color cast from QE at given spectrum
            w_raw = (Q * w_s.reshape(1, -1)).astype(np.float64)  # (3,N)
            g_c = np.sum(w_raw, axis=1)
            g_max = float(np.max(g_c)) if float(np.max(g_c)) > 0 else 1.0

            z = np.zeros((3, h, w), dtype=np.complex128)
            for i_lam in range(wl.shape[0]):
                lam_i = float(wl[i_lam])
                phi_i = phase_coeff / max(lam_i, 1e-12) + phi0
                z += w_raw[:, i_lam].reshape(3, 1, 1) * np.exp(1j * phi_i).reshape(1, h, w)

            a = (z / (g_c.reshape(3, 1, 1) + 1e-12)).real
            I01 = base + contrast * (0.5 + 0.5 * V * a)
            I01 = _safe_clip01(I01)
            I_ideal = (I01 * (g_c.reshape(3, 1, 1) / g_max)).transpose(1, 2, 0)
            I_ideal = _safe_clip01(I_ideal)
            phi = phase_coeff / max(wl_ref, 1e-12) + phi0
        else:
            # Grayscale intensity measurement (spectral integration for white)
            z = np.zeros((h, w), dtype=np.complex128)
            for lam_i, wi in zip(wl, w_s):
                phi_i = phase_coeff / max(float(lam_i), 1e-12) + phi0
                z += float(wi) * np.exp(1j * phi_i)
            I_ideal = base + contrast * (0.5 + 0.5 * V * z.real)
            I_ideal = _safe_clip01(I_ideal)
            phi = phase_coeff / max(wl_ref, 1e-12) + phi0

        I = I_ideal.copy()

        # Optional camera color processing (WB/CCM) in linear space
        if camera_mode in ("rgb", "color", "colour"):
            if bool(params.get("camera_apply_wb", True)):
                wb = np.asarray(params.get("camera_wb_rgb", [1.0, 1.0, 1.0]), dtype=np.float64).reshape(1, 1, 3)
                I = _safe_clip01(I * wb)
            if bool(params.get("camera_apply_ccm", False)):
                ccm = np.asarray(params.get("camera_ccm", np.eye(3)), dtype=np.float64).reshape(3, 3)
                I = I @ ccm.T
                I = _safe_clip01(I)

        # L1: Imaging chain
        if layer.upper() in ("L1", "L2"):
            I = _apply_illumination(
                I,
                xx=xx,
                yy=yy,
                vignetting_strength=float(params["vignetting_strength"]),
                gx=float(params["illumination_gx"]),
                gy=float(params["illumination_gy"]),
                radial=float(params["illumination_radial"]),
            )
            I = _safe_clip01(I)

            # PSF blur (Gaussian / Airy)
            sigma = float(params.get("blur_sigma_px", 0.0))
            psf_model = str(params.get("psf_model", "gaussian"))
            airy_first_zero_px = float(params.get("airy_first_zero_px", 2.2))
            I = _apply_psf_blur(I, sigma_px=sigma, psf_model=psf_model, airy_first_zero_px=airy_first_zero_px)

            # Auto-exposure simulation
            if bool(params.get("auto_exposure", False)):
                target_mean = float(params.get("target_mean", 0.45))
                max_gain = float(params.get("max_gain", 8.0))
                if I.ndim == 2:
                    m = float(np.mean(I))
                else:
                    # Luma-based exposure for RGB
                    m = float(np.mean(0.2126 * I[..., 0] + 0.7152 * I[..., 1] + 0.0722 * I[..., 2]))
                if m > 1e-6:
                    gain = min(max_gain, target_mean / m)
                    I = _safe_clip01(I * gain)

        # L2: Camera chain
        if layer.upper() == "L2":
            # Optional RAW sensor modeling for RGB: Bayer CFA -> noise -> demosaic
            if I.ndim == 3 and str(params.get("camera_sensor", "none")).lower() in ("bayer", "cfa"):
                pattern = str(params.get("camera_cfa_pattern", "RGGB"))
                demosaic = str(params.get("camera_demosaic", "bilinear")).lower()
                mosaic = _rgb_to_bayer_mosaic(I, pattern=pattern)

                # Apply noise at sensor (single plane)
                ppp_raw = float(params.get("photons_per_pixel", 1000.0))
                rne_raw = float(params.get("read_noise_e", 0.0))
                dko_raw = float(params.get("dark_offset", 0.0))
                sat_raw = float(params.get("saturation_level", 1.0))
                mosaic = _apply_camera_noise(
                    mosaic,
                    rng=rng,
                    photons_per_pixel=ppp_raw,
                    read_noise_e=rne_raw,
                    dark_offset=dko_raw,
                    saturation_level=sat_raw,
                )

                if demosaic in ("bilinear", "linear"):
                    I = _demosaic_bilinear(mosaic, pattern=pattern)
                else:
                    # Unknown demosaic -> nearest (mask-fill + blur) fallback
                    I = _demosaic_bilinear(mosaic, pattern=pattern)

            # Per-channel noise parameters (optional). If not provided, use scalar values.
            ppp = params.get("photons_per_pixel_rgb", params.get("photons_per_pixel"))
            rne = params.get("read_noise_e_rgb", params.get("read_noise_e"))
            dko = params.get("dark_offset_rgb", params.get("dark_offset"))
            sat = params.get("saturation_level_rgb", params.get("saturation_level"))

            # If Bayer sensor was used above, noise is already applied at sensor plane.
            if not (I.ndim == 3 and str(params.get("camera_sensor", "none")).lower() in ("bayer", "cfa")):
                I = _apply_camera_noise(
                    I,
                    rng=rng,
                    photons_per_pixel=ppp,
                    read_noise_e=rne,
                    dark_offset=dko,
                    saturation_level=sat,
                )
            I = _apply_occlusion(
                I,
                rng=rng,
                probability=float(params.get("occlusion_probability", 0.0)),
                num_blobs_min=int(params.get("occlusion_num_blobs_min", 0)),
                num_blobs_max=int(params.get("occlusion_num_blobs_max", 0)),
                radius_px_min=int(params.get("occlusion_radius_px_min", 0)),
                radius_px_max=int(params.get("occlusion_radius_px_max", 0)),
            )

        # RGB output is saved as uint8 PNG (Pillow has limited 16-bit RGB support).
        bit_depth = int(self.image.bit_depth)
        if I.ndim == 3 and bit_depth > 8:
            bit_depth = 8
        img_uint = _to_uint(I, bit_depth=bit_depth, gamma=float(self.image.gamma))

        # Optional intermediate maps for debugging / GT export
        maps: Dict[str, np.ndarray] = {}
        if return_maps:
            maps = {
                "t_m": t.astype(np.float32),         # Thickness map (meters)
                "phi_rad": phi.astype(np.float32),   # Phase map (radians)
                "ideal01": I_ideal.astype(np.float32),  # Ideal intensity [0,1]
            }

        return img_uint, maps

    def render_tracks(
        self,
        params: Dict,
        rng: np.random.Generator,
        tracks: Tuple[str, ...] = ("raw", "srgb"),
        layer: str = "L2",
        return_maps: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        v3-style paired rendering: RAW (sensor-linear) and sRGB (ISP-processed).

        This method is designed for top-tier benchmark protocol:
        - RAW track: after sensor (CFA) noise/offset/saturation/quantization
        - sRGB track: after a controllable ISP (WB/CCM/tone/sharpen/JPEG-roundtrip)

        Backward compatibility:
            The legacy `render()` remains unchanged; `render_tracks()` is opt-in.

        Returns:
            outputs: dict with keys in requested tracks ('raw', 'srgb')
            maps: optional intermediate maps
        """
        tracks = tuple(str(t).lower() for t in (tracks or ()))
        h, w = int(self.image.height), int(self.image.width)

        # --- Physics GT ---
        wavelength_m = float(params["wavelength_m"])
        n = float(params["refractive_index"])
        R = float(params["curvature_radius_m"])
        t0 = float(params["t0_m"])
        phi0 = float(params["phase_offset_rad"])
        V = float(params["visibility"])

        cx = (w - 1) / 2.0 + float(params.get("center_dx_px", 0.0))
        cy = (h - 1) / 2.0 + float(params.get("center_dy_px", 0.0))
        xx, yy, dx_m, dy_m, _r = _make_grid(h, w, float(self.image.pixel_size_m), (cx, cy))

        Rx = float(params.get("curvature_radius_x_m", R))
        Ry = float(params.get("curvature_radius_y_m", R))
        tilt_x = float(params.get("tilt_x", 0.0))
        tilt_y = float(params.get("tilt_y", 0.0))
        t = t0 + (dx_m * dx_m) / (2.0 * max(Rx, 1e-12)) + (dy_m * dy_m) / (2.0 * max(Ry, 1e-12)) + tilt_x * dx_m + tilt_y * dy_m
        phase_coeff = (4.0 * np.pi * n) * t  # phi = phase_coeff/λ + phi0

        base = float(params.get("intensity_base", 0.0))
        contrast = float(params.get("intensity_contrast", 1.0))

        # --- Spectrum (SPD) ---
        # Prefer passing the effective light config in params['light_cfg'] for reproducibility.
        light_cfg = params.get("light_cfg", None) or {"mode": str(params.get("light_mode", "narrowband"))}
        spec_num = int(params.get("spectral_num_samples", params.get("white_num_samples", 21)))
        wl, w_s, spec_meta = build_spd(cfg=light_cfg, fallback_center_m=wavelength_m, num_samples=spec_num, rng=rng)
        # For benchmark semantics: set the reference wavelength to the *effective center*
        # of the sampled spectrum so that downstream tasks/baselines have a consistent λ.
        if isinstance(spec_meta, dict) and "center_m" in spec_meta:
            try:
                params["wavelength_m"] = float(spec_meta["center_m"])
            except Exception:
                pass
        wl_ref = float(params.get("white_center_wavelength_m", wavelength_m))

        # --- Camera QE (RGB response) ---
        rgb_cfg = params.get("camera_rgb_cfg", None) or {"profile": str(params.get("camera_rgb_profile", "generic_rgb_v1"))}
        # v31-2: QE calibration semantics (absolute/relative_shape/per_channel_norm)
        if "qe_calibration_mode" not in rgb_cfg:
            rgb_cfg = dict(rgb_cfg)
            rgb_cfg["qe_calibration_mode"] = str(params.get("qe_calibration_mode", "absolute"))
        cam_resp = build_camera_response(rgb_cfg=rgb_cfg, wavelengths_m=wl)
        Q = cam_resp.response_rgb  # (3,N)

        # Spectral weights per channel: w_c(λ) = SPD(λ)·QE_c(λ) (NO per-channel normalization)
        # Why: per-channel normalization artificially removes color cast and makes RGB look grayscale.
        w_raw = (Q * w_s.reshape(1, -1)).astype(np.float64)  # (3,N)
        g_c = np.sum(w_raw, axis=1)  # (3,), channel DC gains
        g_max = float(np.max(g_c)) if float(np.max(g_c)) > 0 else 1.0

        # Complex spectral integral: sum w(λ) * exp(i*phi(λ))
        # Partial coherence naturally reduces |sum| at large OPD, washing out high-order fringes.
        z = np.zeros((3, h, w), dtype=np.complex128)
        for i_lam in range(wl.shape[0]):
            lam_i = float(wl[i_lam])
            phi_i = phase_coeff / max(lam_i, 1e-12) + phi0
            z += w_raw[:, i_lam].reshape(3, 1, 1) * np.exp(1j * phi_i).reshape(1, h, w)

        # Convert to intensity in [0,1] with coherence-aware contrast, then apply channel gains.
        # Normalize by DC gain per channel for contrast term stability, but keep absolute gain via g_c/g_max.
        a = (z / (g_c.reshape(3, 1, 1) + 1e-12)).real  # in [-1,1], magnitude reduced by coherence
        I01 = base + contrast * (0.5 + 0.5 * V * a)  # (3,h,w)
        I01 = _safe_clip01(I01)
        I_linear = (I01 * (g_c.reshape(3, 1, 1) / g_max)).transpose(1, 2, 0)  # (h,w,3)
        I_linear = _safe_clip01(I_linear)

        # --- L1 imaging chain (illumination + PSF) ---
        if layer.upper() in ("L1", "L2"):
            I_linear = _apply_illumination(
                I_linear,
                xx=xx,
                yy=yy,
                vignetting_strength=float(params.get("vignetting_strength", 0.0)),
                gx=float(params.get("illumination_gx", 0.0)),
                gy=float(params.get("illumination_gy", 0.0)),
                radial=float(params.get("illumination_radial", 0.0)),
            )
            I_linear = _safe_clip01(I_linear)

            sigma = float(params.get("blur_sigma_px", 0.0))
            psf_model = str(params.get("psf_model", "gaussian"))
            airy_first_zero_px = float(params.get("airy_first_zero_px", 2.2))
            I_linear = _apply_psf_blur(I_linear, sigma_px=sigma, psf_model=psf_model, airy_first_zero_px=airy_first_zero_px)
            I_linear = _safe_clip01(I_linear)

            if bool(params.get("auto_exposure", False)):
                target_mean = float(params.get("target_mean", 0.45))
                max_gain = float(params.get("max_gain", 8.0))
                m = float(np.mean(0.2126 * I_linear[..., 0] + 0.7152 * I_linear[..., 1] + 0.0722 * I_linear[..., 2]))
                if m > 1e-6:
                    gain = min(max_gain, target_mean / m)
                    I_linear = _safe_clip01(I_linear * gain)

        outputs: Dict[str, np.ndarray] = {}

        # --- L2 sensor + ISP ---
        if layer.upper() == "L2":
            sensor = str(params.get("camera_sensor", "bayer")).lower()
            pattern = str(params.get("camera_cfa_pattern", "RGGB"))
            demosaic = str(params.get("camera_demosaic", "bilinear")).lower()

            # Sensor physical parameters (Step A)
            adc_bits = int(params.get("raw_bit_depth", params.get("adc_bit_depth", 12)))
            black_level_dn = float(params.get("black_level_dn", 64.0 if adc_bits <= 12 else 256.0))
            gain_e_per_dn = float(params.get("gain_e_per_dn", 1.0))
            full_well_e = float(params.get("full_well_e", (2**adc_bits - 1) * gain_e_per_dn))
            raw_pack_16bit = bool(params.get("raw_pack_16bit", True))

            # FPN (instance-level)
            fpn_enable = bool(params.get("fpn_enable", False))
            instance_id = int(params.get("camera_instance_id", 0))
            if fpn_enable:
                fpn = make_fpn(
                    base_seed=int(params.get("seed_base", 12345)),
                    instance_id=instance_id,
                    h=h,
                    w=w,
                    channels=1,  # mosaic plane by default
                    prnu_sigma=float(params.get("fpn_prnu_sigma", 0.01)),
                    dsnu_sigma=float(params.get("fpn_dsnu_sigma", 0.002)),
                    blur_sigma_px=float(params.get("fpn_blur_sigma_px", 8.0)),
                )
            else:
                fpn = None

            # Sensor stage
            if sensor in ("bayer", "cfa"):
                mosaic = _rgb_to_bayer_mosaic(I_linear, pattern=pattern)
                mosaic = apply_fpn(mosaic, fpn=fpn)  # PRNU/DSNU at sensor plane

                # Step A: produce quantized raw DN with physical unit chain
                dn_q = _apply_sensor_physics_dn(
                    mosaic,
                    rng=rng,
                    exposure_e_at_1=float(params.get("photons_per_pixel", 1000.0)),
                    read_noise_e=float(params.get("read_noise_e", 0.0)),
                    dark_offset_frac=float(params.get("dark_offset", 0.0)),
                    full_well_e=full_well_e,
                    saturation_level=float(params.get("saturation_level", 1.0)),
                    gain_e_per_dn=gain_e_per_dn,
                    black_level_dn=black_level_dn,
                    adc_bit_depth=adc_bits,
                )

                # RAW track (quantized mosaic)
                if "raw" in tracks:
                    # Optionally pack N-bit DN into 16-bit for visualization (left shift).
                    shift = int(max(0, 16 - int(adc_bits)))
                    raw_uint = dn_q.astype(np.uint16)
                    if raw_pack_16bit and shift > 0:
                        raw_uint = (raw_uint << shift).astype(np.uint16)
                    outputs["raw"] = raw_uint
                    outputs.setdefault("_meta", {})
                    if isinstance(outputs["_meta"], dict):
                        outputs["_meta"]["raw_adc_bit_depth"] = int(adc_bits)
                        outputs["_meta"]["raw_black_level_dn"] = float(black_level_dn)
                        outputs["_meta"]["raw_gain_e_per_dn"] = float(gain_e_per_dn)
                        outputs["_meta"]["raw_full_well_e"] = float(full_well_e)
                        outputs["_meta"]["raw_pack_16bit"] = bool(raw_pack_16bit)
                        outputs["_meta"]["raw_pack_shift"] = int(shift)

                # Demosaic to linear RGB for ISP
                # Convert DN back to linear [0,1] for ISP (subtract black level, scale by saturation electrons)
                dn_lin = dn_q.astype(np.float64) - float(black_level_dn)
                dn_lin = np.clip(dn_lin, 0.0, float((2**adc_bits) - 1))
                e_lin = dn_lin * float(max(gain_e_per_dn, 1e-6))
                sat_e = float(max(full_well_e, 1.0)) * float(np.clip(float(params.get("saturation_level", 1.0)), 0.0, 1.0))
                sat_e = float(max(sat_e, 1.0))
                mosaic01 = np.clip(e_lin / sat_e, 0.0, 1.0)

                if demosaic in ("bilinear", "linear"):
                    rgb_lin = _demosaic_bilinear(mosaic01, pattern=pattern)
                else:
                    rgb_lin = _demosaic_bilinear(mosaic01, pattern=pattern)
            else:
                # Non-Bayer sensor: treat as linear RGB + per-channel noise
                rgb_lin = _apply_camera_noise(
                    I_linear,
                    rng=rng,
                    photons_per_pixel=params.get("photons_per_pixel_rgb", params.get("photons_per_pixel", 1000.0)),
                    read_noise_e=params.get("read_noise_e_rgb", params.get("read_noise_e", 0.0)),
                    dark_offset=params.get("dark_offset_rgb", params.get("dark_offset", 0.0)),
                    saturation_level=params.get("saturation_level_rgb", params.get("saturation_level", 1.0)),
                )

            # Occlusion at the very end (applies to both tracks)
            if bool(params.get("occlusion_probability", 0.0)) > 0:
                rgb_lin = _apply_occlusion(
                    rgb_lin,
                    rng=rng,
                    probability=float(params.get("occlusion_probability", 0.0)),
                    num_blobs_min=int(params.get("occlusion_num_blobs_min", 0)),
                    num_blobs_max=int(params.get("occlusion_num_blobs_max", 0)),
                    radius_px_min=int(params.get("occlusion_radius_px_min", 0)),
                    radius_px_max=int(params.get("occlusion_radius_px_max", 0)),
                )

            # sRGB track via ISP
            if "srgb" in tracks:
                isp_cfg = params.get("isp_cfg", {}) or {}
                isp = ISPConfig(
                    enable=bool(isp_cfg.get("enable", True)),
                    tone_curve=str(isp_cfg.get("tone_curve", "gamma")),
                    gamma=float(isp_cfg.get("gamma", 2.2)),
                    sharpen_sigma_px=float(isp_cfg.get("sharpen_sigma_px", 0.0)),
                    sharpen_amount=float(isp_cfg.get("sharpen_amount", 0.0)),
                    jpeg_roundtrip=bool(isp_cfg.get("jpeg_roundtrip", False)),
                    jpeg_quality=int(isp_cfg.get("jpeg_quality", 95)),
                )
                srgb_uint8 = linear_rgb_to_srgb_uint8(
                    rgb01_linear=_safe_clip01(rgb_lin),
                    wb_rgb=params.get("camera_wb_rgb", [1.0, 1.0, 1.0]),
                    apply_wb=bool(params.get("camera_apply_wb", True)),
                    ccm=params.get("camera_ccm", np.eye(3)),
                    apply_ccm=bool(params.get("camera_apply_ccm", False)),
                    isp=isp,
                )
                outputs["srgb"] = srgb_uint8

        maps: Dict[str, np.ndarray] = {}
        if return_maps:
            maps = {
                "t_m": t.astype(np.float32),
                "phi_rad": (phase_coeff / max(wl_ref, 1e-12) + phi0).astype(np.float32),
                "ideal_rgb01": I_linear.astype(np.float32),
                "spectrum_meta": np.array([0.0], dtype=np.float32),  # placeholder (meta stored in params)
            }

        # Attach lightweight provenance into outputs dict (for caller to write into labels if desired)
        outputs.setdefault("_meta", {})
        if isinstance(outputs["_meta"], dict):
            outputs["_meta"].update(
                {
                    "light_spectrum": spec_meta,
                    "camera_response_id": cam_resp.profile_id,
                    "camera_response_source": cam_resp.source,
                    "camera_response_sha256": cam_resp.sha256,
                    "qe_calibration_mode": str(rgb_cfg.get("qe_calibration_mode", "absolute")),
                }
            )

        return outputs, maps
