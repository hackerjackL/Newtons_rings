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
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create coordinate grids for simulation.
    
    Returns:
        xx: x-coordinates in pixels
        yy: y-coordinates in pixels
        r: radial distance from center in meters
    """
    yy, xx = np.indices((h, w), dtype=np.float64)
    cx, cy = center_xy_px
    dx = (xx - cx) * pixel_size_m
    dy = (yy - cy) * pixel_size_m
    r = np.sqrt(dx * dx + dy * dy)
    return xx, yy, r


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
    h, w = img.shape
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

    return img * grad * vign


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
    
    h, w = img.shape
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
    
    return img * mask


def _apply_camera_noise(
    img01: np.ndarray,
    rng: np.random.Generator,
    photons_per_pixel: float,
    read_noise_e: float,
    dark_offset: float,
    saturation_level: float,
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

    # Dark current / bias offset
    img01 = _safe_clip01(img01 + dark_offset)

    # Saturation (full-well / ADC clipping)
    img01 = np.clip(img01, 0.0, float(saturation_level))

    # Poisson shot noise
    lam = img01 * photons_per_pixel
    lam = np.clip(lam, 0.0, 1e9)
    shot = rng.poisson(lam=lam).astype(np.float64) / max(photons_per_pixel, 1e-12)

    # Gaussian read noise
    if read_noise_e > 0:
        noise_sigma = read_noise_e / max(photons_per_pixel, 1e-12)
        shot = shot + rng.normal(loc=0.0, scale=noise_sigma, size=img01.shape)

    return _safe_clip01(shot)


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
    return (img01 * levels + 0.5).astype(np.uint16 if bit_depth > 8 else np.uint8)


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

        # Center position (pixels)
        cx = (w - 1) / 2.0 + float(params.get("center_dx_px", 0.0))
        cy = (h - 1) / 2.0 + float(params.get("center_dy_px", 0.0))

        xx, yy, r = _make_grid(h, w, float(self.image.pixel_size_m), (cx, cy))

        # Thin film thickness (paraxial approximation): t(r) = t₀ + r²/(2R)
        t = t0 + (r * r) / (2.0 * max(R, 1e-12))

        # Intensity scaling parameters
        base = float(params.get("intensity_base", 0.0))
        contrast = float(params.get("intensity_contrast", 1.0))

        # Spectral integration for white light mode
        if light_mode in ("white", "white_spectrum", "broadband"):
            center = float(params.get("white_center_wavelength_m", wavelength_m))
            fwhm = float(params.get("white_fwhm_m", 2.0e-7))
            num = int(params.get("white_num_samples", 21))
            wl, wgt = _spectral_grid(center_m=center, fwhm_m=fwhm, num=num)

            # Accumulate cos(φ) weighted by spectral distribution
            cos_acc = np.zeros((h, w), dtype=np.float64)
            for lam_i, wi in zip(wl, wgt):
                phi_i = (4.0 * np.pi * n / max(float(lam_i), 1e-12)) * t + phi0
                cos_acc += float(wi) * np.cos(phi_i)

            I_ideal = base + contrast * (0.5 + 0.5 * V * cos_acc)
            I_ideal = _safe_clip01(I_ideal)
            
            # Store reference phase at center wavelength for visualization
            phi = (4.0 * np.pi * n / max(center, 1e-12)) * t + phi0
        else:
            # Monochrome / narrowband: single wavelength
            phi = (4.0 * np.pi * n / max(wavelength_m, 1e-12)) * t + phi0
            I_ideal = base + contrast * (0.5 + 0.5 * V * np.cos(phi))
            I_ideal = _safe_clip01(I_ideal)

        I = I_ideal.copy()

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

            # PSF blur (Gaussian approximation)
            sigma = float(params["blur_sigma_px"])
            if sigma > 0:
                I = gaussian_filter(I, sigma=sigma, mode="reflect")

            # Auto-exposure simulation
            if bool(params.get("auto_exposure", False)):
                target_mean = float(params.get("target_mean", 0.45))
                max_gain = float(params.get("max_gain", 8.0))
                m = float(np.mean(I))
                if m > 1e-6:
                    gain = min(max_gain, target_mean / m)
                    I = _safe_clip01(I * gain)

        # L2: Camera chain
        if layer.upper() == "L2":
            I = _apply_camera_noise(
                I,
                rng=rng,
                photons_per_pixel=float(params["photons_per_pixel"]),
                read_noise_e=float(params["read_noise_e"]),
                dark_offset=float(params["dark_offset"]),
                saturation_level=float(params["saturation_level"]),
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

        img_uint = _to_uint(I, bit_depth=int(self.image.bit_depth), gamma=float(self.image.gamma))

        # Optional intermediate maps for debugging / GT export
        maps: Dict[str, np.ndarray] = {}
        if return_maps:
            maps = {
                "t_m": t.astype(np.float32),         # Thickness map (meters)
                "phi_rad": phi.astype(np.float32),   # Phase map (radians)
                "ideal01": I_ideal.astype(np.float32),  # Ideal intensity [0,1]
            }

        return img_uint, maps
