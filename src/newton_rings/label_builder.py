"""
Label builder utilities for Newton's Rings dataset.

Constructs structured label fields:
- domains: Diagnosable domain tags for v3 taxonomy (light/cam/sensor/optics/isp)
- obs_meta: Observation semantics metadata (RAW/sRGB/FFT)
- FFT log-spectrum computation

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def infer_track_from_image_rel(image_rel: str) -> str:
    """Infer observation track from relative image path."""
    p = str(image_rel or "").replace("\\", "/").lower()
    if p.startswith("images_raw/"):
        return "raw"
    if p.startswith("images_srgb/") or p.startswith("images/"):
        # legacy images/ treated as 'srgb' observation track
        return "srgb"
    if p.startswith("images_fft/"):
        return "fft"
    return "image"


def bandwidth_bin_from_light_meta(light_meta: Dict[str, Any]) -> str:
    """
    Map a continuous bandwidth parameter to a small, stable discrete bin.

    This is used only for **report stratification** (not as a physics claim).
    """
    if not isinstance(light_meta, dict) or not light_meta:
        return "unknown"
    mode = str(light_meta.get("mode", "unknown")).lower()
    # If we have explicit FWHM, bin it in nm.
    fwhm_nm = light_meta.get("fwhm_nm", None)
    if fwhm_nm is None and "fwhm_m" in light_meta and light_meta.get("fwhm_m") is not None:
        try:
            fwhm_nm = float(light_meta.get("fwhm_m")) * 1e9
        except Exception:
            fwhm_nm = None
    try:
        if fwhm_nm is not None:
            x = float(fwhm_nm)
            if x <= 2.0:
                return "line"
            if x <= 20.0:
                return "narrow"
            if x <= 80.0:
                return "medium"
            return "broad"
    except Exception:
        pass
    # Fall back to mode-based binning
    if mode in ("monochrome", "narrowband"):
        return "line"
    if mode in ("white",):
        return "broad"
    return "unknown"


def domains_from_sim_params(sim_params: Dict[str, Any], image_rel: str) -> Dict[str, Any]:
    """
    Build v3 diagnosable domain tags.

    These fields are designed for **grouped reporting** and **protocol clarity**.
    They should remain stable across versions.
    """
    sp = sim_params if isinstance(sim_params, dict) else {}

    # Light
    lm = sp.get("light_spectrum_meta", {}) if isinstance(sp.get("light_spectrum_meta", None), dict) else {}
    light_mode = str(sp.get("light_mode", "unknown")).lower()
    spectrum_id = str(lm.get("spectrum_id", lm.get("spectrum_id", "unknown")))
    family_id = str(lm.get("family_id", "unknown"))
    shape = str(lm.get("shape", "unknown"))
    if family_id == "unknown":
        # Derive from template ids for spd mode when possible (semantic, not exact).
        sid = str(lm.get("spectrum_id", "") or sp.get("camera_rgb_profile", "")).lower()
        if "sodium" in sid or "589" in sid:
            family_id = "sodium"
        elif "halogen" in sid:
            family_id = "halogen"
        elif "led_white" in sid or "white" in sid:
            family_id = "led_white"
        elif light_mode in ("narrowband", "monochrome"):
            family_id = "led_narrowband"
        elif light_mode in ("white",):
            family_id = "white"

    anchor = False
    try:
        c_nm = float(lm.get("center_nm", float(lm.get("center_m", 0.0)) * 1e9))
        anchor = (abs(c_nm - 589.3) <= 1.5) or (family_id == "sodium")
    except Exception:
        anchor = (family_id == "sodium")

    bandwidth_bin = bandwidth_bin_from_light_meta(lm)

    # Camera / sensor
    cam_mode = str(sp.get("camera_mode", "gray")).lower()
    cam_profile = str(sp.get("camera_response_id", sp.get("camera_rgb_profile", "none")))
    cam_qe_source = str(sp.get("camera_response_source", "unknown"))
    cam_qe_sha = sp.get("camera_response_sha256", None)
    sensor = str(sp.get("camera_sensor", "none")).lower()
    cfa = str(sp.get("camera_cfa_pattern", "none")).upper()
    instance_id = sp.get("camera_instance_id", None)

    # Optics
    psf_model = str(sp.get("psf_model", "unknown")).lower()

    # ISP
    isp_cfg = sp.get("isp_cfg", {}) if isinstance(sp.get("isp_cfg", None), dict) else {}
    tone = str(isp_cfg.get("tone_curve", "unknown")).lower()
    jpg = bool(isp_cfg.get("jpeg_roundtrip", False))
    # Track (what `image` points to)
    track = infer_track_from_image_rel(image_rel)

    return {
        "light": {
            "mode": light_mode,
            "family_id": family_id,
            "shape": shape,
            "bandwidth_bin": bandwidth_bin,
            "spectrum_id": str(lm.get("spectrum_id", spectrum_id)),
            "sha256": lm.get("sha256", None),
            "anchor": bool(anchor),
        },
        "cam": {
            "mode": cam_mode,
            "profile_id": cam_profile,
            "qe_source": cam_qe_source,
            "qe_sha256": cam_qe_sha,
        },
        "sensor": {
            "sensor": sensor,
            "cfa_pattern": cfa,
            "instance_id": int(instance_id) if instance_id is not None else None,
        },
        "optics": {
            "psf_model": psf_model,
        },
        "isp": {
            "tone_curve": tone,
            "jpeg_roundtrip": bool(jpg),
        },
        "track": track,
    }


def obs_meta_from_sim_params(sim_params: Dict[str, Any], sim_meta_out: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Observation semantics metadata (RAW/ISP/FFT/Sequence).
    """
    sp = sim_params if isinstance(sim_params, dict) else {}
    meta = sim_meta_out if isinstance(sim_meta_out, dict) else {}
    out: Dict[str, Any] = {}

    # RAW semantics: prefer render_tracks meta, fallback to sim_params
    raw = {}
    for k_src, k_out in (
        ("raw_adc_bit_depth", "adc_bit_depth"),
        ("raw_black_level_dn", "black_level_dn"),
        ("raw_gain_e_per_dn", "gain_e_per_dn"),
        ("raw_full_well_e", "full_well_e"),
        ("raw_pack_16bit", "pack_16bit"),
        ("raw_pack_shift", "pack_shift"),
    ):
        if k_src in meta:
            raw[k_out] = meta.get(k_src)
    if not raw:
        # fallback: these fields exist in v3 sim_params
        for k in ("adc_bit_depth", "black_level_dn", "gain_e_per_dn", "full_well_e", "raw_pack_16bit"):
            if k in sp:
                raw[k] = sp.get(k)
        if "raw_bit_depth" in sp and "adc_bit_depth" not in raw:
            raw["adc_bit_depth"] = sp.get("raw_bit_depth")
    if raw:
        out["raw"] = raw

    # sRGB/ISP semantics
    isp_cfg = sp.get("isp_cfg", {}) if isinstance(sp.get("isp_cfg", None), dict) else {}
    out["srgb"] = {
        "isp": {
            "enable": bool(isp_cfg.get("enable", True)),
            "tone_curve": str(isp_cfg.get("tone_curve", "gamma")),
            "gamma": float(isp_cfg.get("gamma", 2.2)) if isp_cfg.get("gamma", None) is not None else None,
            "sharpen_sigma_px": float(isp_cfg.get("sharpen_sigma_px", 0.0)) if isp_cfg.get("sharpen_sigma_px", None) is not None else None,
            "sharpen_amount": float(isp_cfg.get("sharpen_amount", 0.0)) if isp_cfg.get("sharpen_amount", None) is not None else None,
            "jpeg_roundtrip": bool(isp_cfg.get("jpeg_roundtrip", False)),
            "jpeg_quality": int(isp_cfg.get("jpeg_quality", 95)) if isp_cfg.get("jpeg_quality", None) is not None else None,
        }
    }
    return out


def _fft_core(g: np.ndarray) -> np.ndarray:
    """
    Core FFT computation with windowing and normalization.
    
    Args:
        g: 2D float64 array in [0, 1] range
    
    Returns:
        uint8 log-magnitude spectrum
    """
    g = np.asarray(g, dtype=np.float64)
    h, w = int(g.shape[0]), int(g.shape[1])

    # Remove DC and reduce boundary leakage (cross artifacts) via windowing
    g = g - float(np.mean(g))
    if h >= 4 and w >= 4:
        wy = np.hanning(h).astype(np.float64)
        wx = np.hanning(w).astype(np.float64)
        g = g * (wy[:, None] * wx[None, :])

    F = np.fft.fftshift(np.fft.fft2(g))
    mag = np.log1p(np.abs(F))

    # Robust normalization: percentile clipping beats per-image min/max for readability
    # (prevents a few extreme bins near center from crushing the dynamic range)
    lo = float(np.percentile(mag, 1.0))
    hi = float(np.percentile(mag, 99.5))
    if not np.isfinite(lo):
        lo = float(np.min(mag))
    if not np.isfinite(hi) or hi <= lo:
        hi = float(np.max(mag))

    mag = np.clip(mag, lo, hi)
    mag = (mag - lo) / float(max(hi - lo, 1e-12))
    return (mag * 255.0 + 0.5).astype(np.uint8)


def fft_log_spectrum_uint8(img: np.ndarray) -> np.ndarray:
    """
    Compute a display-friendly log-magnitude FFT spectrum (uint8, single channel).
    
    This version is for sRGB images (post-demosaic), and may contain artifacts
    from the Bayer demosaic process at high frequencies.

    Notes:
    - This is a *method track* representation, not a physics measurement claim.
    - We use log1p(|FFT|) and normalize per-image for robustness benchmarking.
    """
    x = np.asarray(img)
    if x.ndim == 3 and x.shape[-1] == 3:
        # Convert to luma for a stable single-channel spectrum
        if x.dtype == np.uint16:
            rgb = x.astype(np.float64) / 65535.0
        else:
            rgb = x.astype(np.float64) / 255.0
        g = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    else:
        if x.dtype == np.uint16:
            g = x.astype(np.float64) / 65535.0
        else:
            g = x.astype(np.float64) / 255.0

    return _fft_core(g)


def fft_log_spectrum_from_raw_uint8(raw_img: np.ndarray) -> np.ndarray:
    """
    Compute a physics-clean log-magnitude FFT spectrum from RAW Bayer mosaic.
    
    This version operates on the RAW image (single-channel Bayer mosaic) BEFORE
    demosaic, producing a spectrum free of demosaic artifacts. This is the 
    preferred track for physics analysis and optical metrology.
    
    For Bayer images, we use the green channel (2x2 downsampled) which has
    the highest sampling density and is most representative of the luminance.
    
    Notes:
    - Source: RAW Bayer mosaic (pre-demosaic)
    - No demosaic artifacts at high frequencies
    - Suitable for: physics analysis, coherence measurement, fringe counting
    """
    x = np.asarray(raw_img)
    
    # Handle different input formats
    if x.ndim == 3 and x.shape[-1] == 3:
        # Already demosaiced RGB - fall back to luma conversion
        # (This shouldn't happen if called correctly, but handle gracefully)
        if x.dtype == np.uint16:
            rgb = x.astype(np.float64) / 65535.0
        else:
            rgb = x.astype(np.float64) / 255.0
        g = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    else:
        # Single channel - assume Bayer mosaic or grayscale
        if x.dtype == np.uint16:
            g = x.astype(np.float64) / 65535.0
        else:
            g = x.astype(np.float64) / 255.0
        
        # For Bayer mosaic, extract green channel (highest density)
        # RGGB pattern: G at (0,1), (1,0) positions
        # We take a 2x2 downsampled version using the average of G pixels
        h, w = g.shape
        if h >= 4 and w >= 4:
            # Extract G1 at (0,1) and G2 at (1,0) from each 2x2 block
            g1 = g[0::2, 1::2]  # G at row 0, col 1
            g2 = g[1::2, 0::2]  # G at row 1, col 0
            # Average the two green channels for better SNR
            g = (g1 + g2) / 2.0

    return _fft_core(g)
