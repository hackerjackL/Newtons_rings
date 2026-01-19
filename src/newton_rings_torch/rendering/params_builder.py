"""
Parameter builder for Newton's Rings rendering.

Constructs simulator parameters from sampled values and meta-configuration.

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def build_sample_params(
    flat_sample: Dict[str, float],
    meta: Dict[str, Any],
    img_h: int,
    img_w: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Build simulator parameters from sampled values and meta-configuration.
    
    Handles:
    - Center offset sampling
    - Occlusion parameters
    - Light mode specific parameters
    - Camera simulation parameters
    
    Args:
        flat_sample: Flattened parameter sample dictionary
        meta: Meta-configuration dictionary
        img_h: Image height in pixels
        img_w: Image width in pixels
        rng: NumPy random generator
    
    Returns:
        Complete simulator parameters dictionary
    """
    p = dict(flat_sample)

    # Center offset (Prefer sampled flat_sample, fallback to meta)
    if "center_dx_px" in p and "center_dy_px" in p:
        dx = float(p["center_dx_px"])
        dy = float(p["center_dy_px"])
    else:
        max_abs = float(meta.get("center_offset_px", {}).get("max_abs", 0.0))
        dx = float(rng.uniform(-max_abs, max_abs)) if max_abs > 0 else 0.0
        dy = float(rng.uniform(-max_abs, max_abs)) if max_abs > 0 else 0.0

    # Occlusion meta-parameters
    occ = meta.get("occlusion", {})
    occ_prob = float(occ.get("probability", 0.0))
    num_blobs = occ.get("num_blobs", {})
    radius_px = occ.get("radius_px", {})

    # Light source configuration
    light_cfg = meta.get("_cfg_light", {}) or {}
    light_mode = str(light_cfg.get("mode", "narrowband")).lower()

    # Reference wavelength depends on light mode
    if light_mode in ("monochrome", "mono"):
        lam_ref = float(light_cfg.get("monochrome", {}).get("wavelength_m", p.get("wavelength_m", 5.5e-7)))
    elif light_mode in ("white", "white_spectrum", "broadband"):
        lam_ref = float(p.get("white_center_wavelength_m", p.get("wavelength_m", 5.5e-7)))
    else:
        lam_ref = float(p.get("wavelength_m", 5.5e-7))

    params = {
        # Light source
        "light_mode": light_mode,
        "wavelength_m": lam_ref,
        "light_cfg": light_cfg,
        
        # Physical parameters
        "refractive_index": p["refractive_index"],
        "curvature_radius_m": p["curvature_radius_m"],
        "curvature_radius_x_m": p.get("curvature_radius_x_m", p["curvature_radius_m"]),
        "curvature_radius_y_m": p.get("curvature_radius_y_m", p["curvature_radius_m"]),
        "t0_m": p["t0_m"],
        "phase_offset_rad": p["phase_offset_rad"],
        "visibility": p["visibility"],
        "tilt_x": p.get("tilt_x", 0.0),
        "tilt_y": p.get("tilt_y", 0.0),
        
        # Intensity scaling
        "intensity_base": p.get("intensity_base", 0.0),
        "intensity_contrast": p.get("intensity_contrast", 1.0),
        
        # Illumination
        "illumination_gx": p.get("illumination_gradient.gx", 0.0),
        "illumination_gy": p.get("illumination_gradient.gy", 0.0),
        "illumination_radial": p.get("illumination_gradient.radial", 0.0),
        "vignetting_strength": p.get("vignetting_strength", 0.0),
        
        # Imaging
        "blur_sigma_px": p.get("blur_sigma_px", 0.0),
        "center_dx_px": dx,
        "center_dy_px": dy,
        
        # Camera noise model
        "photons_per_pixel": p.get("photons_per_pixel", 1000.0),
        "read_noise_e": p.get("read_noise_e", 0.0),
        "dark_offset": p.get("dark_offset", 0.0),
        "saturation_level": p.get("saturation_level", 1.0),
        
        # Occlusion
        "occlusion_probability": occ_prob,
        "occlusion_num_blobs_min": int(num_blobs.get("min", 0)),
        "occlusion_num_blobs_max": int(num_blobs.get("max", 0)),
        "occlusion_radius_px_min": int(radius_px.get("min", 0)),
        "occlusion_radius_px_max": int(radius_px.get("max", 0)),
        
        # Image metadata
        "pixel_size_m": float(meta.get("image", {}).get("pixel_size_m", np.nan)),
        "image_height": int(img_h),
        "image_width": int(img_w),
    }

    # White light specific parameters
    if light_mode in ("white", "white_spectrum", "broadband"):
        white_cfg = light_cfg.get("white", {}) or {}
        params["white_center_wavelength_m"] = float(p.get("white_center_wavelength_m", lam_ref))
        params["white_fwhm_m"] = float(p.get("white_fwhm_m", white_cfg.get("fwhm_m", 2.0e-7)))
        params["white_num_samples"] = int(white_cfg.get("num_wavelength_samples", 21))
        params["spectral_num_samples"] = int(white_cfg.get("num_wavelength_samples", 21))
    else:
        params["spectral_num_samples"] = int(light_cfg.get("spectral_num_samples", 21))

    # Camera auto-exposure
    cam = meta.get("_cfg_camera", {})
    if isinstance(cam, dict) and cam:
        params["auto_exposure"] = bool(cam.get("auto_exposure", False))
        params["target_mean"] = float(cam.get("target_mean", 0.45))
        params["max_gain"] = float(cam.get("max_gain", 8.0))

        params["camera_mode"] = str(cam.get("mode", "gray")).lower()
        if params["camera_mode"] in ("rgb", "color", "colour"):
            rgb_cfg = cam.get("rgb", {}) or {}
            if not rgb_cfg:
                rgb_keys = (
                    "sensor",
                    "profile",
                    "qe_calibration_mode",
                    "apply_wb",
                    "wb_rgb",
                    "wb_rgb_range",
                    "apply_ccm",
                    "ccm",
                    "cfa_pattern",
                    "demosaic",
                    "raw_bit_depth",
                    "photons_per_pixel_rgb",
                    "read_noise_e_rgb",
                    "dark_offset_rgb",
                    "saturation_level_rgb",
                )
                rgb_cfg = {k: cam[k] for k in rgb_keys if k in cam}
            params["camera_rgb_cfg"] = rgb_cfg
            params["qe_calibration_mode"] = str(rgb_cfg.get("qe_calibration_mode", cam.get("qe_calibration_mode", "absolute")))
            prof = rgb_cfg.get("profile", "generic_rgb_v1")
            if isinstance(prof, list) and len(prof) > 0:
                prof = str(rng.choice(prof))
            params["camera_rgb_profile"] = str(prof)
            params["camera_apply_wb"] = bool(rgb_cfg.get("apply_wb", True))

            if "wb_rgb_range" in rgb_cfg and isinstance(rgb_cfg["wb_rgb_range"], list) and len(rgb_cfg["wb_rgb_range"]) == 3:
                wb = []
                for ch in rgb_cfg["wb_rgb_range"]:
                    lo, hi = float(ch[0]), float(ch[1])
                    wb.append(float(rng.uniform(lo, hi)))
                params["camera_wb_rgb"] = wb
            else:
                params["camera_wb_rgb"] = list(rgb_cfg.get("wb_rgb", [1.0, 1.0, 1.0]))
            params["camera_apply_ccm"] = bool(rgb_cfg.get("apply_ccm", False))
            params["camera_ccm"] = rgb_cfg.get("ccm", np.eye(3).tolist())

            sensor = str(rgb_cfg.get("sensor", "none")).lower()
            if sensor in ("bayer", "cfa"):
                params["camera_sensor"] = "bayer"
                params["camera_cfa_pattern"] = str(rgb_cfg.get("cfa_pattern", "RGGB"))
                params["camera_demosaic"] = str(rgb_cfg.get("demosaic", "bilinear"))
            else:
                params["camera_sensor"] = "none"
                params["camera_cfa_pattern"] = "none"
                params["camera_demosaic"] = "none"

            params["isp_cfg"] = cam.get("isp", {}) or {}
            params["raw_bit_depth"] = int(cam.get("raw_bit_depth", rgb_cfg.get("raw_bit_depth", 12)))

            sensor_phys = cam.get("sensor_physics", {}) or {}
            params["adc_bit_depth"] = int(sensor_phys.get("adc_bit_depth", params["raw_bit_depth"]))
            params["black_level_dn"] = float(sensor_phys.get("black_level_dn", 64.0 if params["adc_bit_depth"] <= 12 else 256.0))
            params["gain_e_per_dn"] = float(sensor_phys.get("gain_e_per_dn", 1.0))
            fw_default = (2 ** int(params["adc_bit_depth"]) - 1) * float(params["gain_e_per_dn"])
            params["full_well_e"] = float(sensor_phys.get("full_well_e", fw_default))
            params["raw_pack_16bit"] = bool(sensor_phys.get("raw_pack_16bit", False))

            inst = cam.get("instances", {}) or {}
            params["fpn_enable"] = bool(inst.get("fpn_enable", False))
            params["fpn_prnu_sigma"] = float(inst.get("prnu_sigma", 0.01))
            params["fpn_dsnu_sigma"] = float(inst.get("dsnu_sigma", 0.002))
            params["fpn_blur_sigma_px"] = float(inst.get("blur_sigma_px", 8.0))
            params["seed_base"] = int(meta.get("_seed_base", 12345))

            if "photons_per_pixel_rgb" in rgb_cfg:
                params["photons_per_pixel_rgb"] = list(rgb_cfg["photons_per_pixel_rgb"])
            if "read_noise_e_rgb" in rgb_cfg:
                params["read_noise_e_rgb"] = list(rgb_cfg["read_noise_e_rgb"])
            if "dark_offset_rgb" in rgb_cfg:
                params["dark_offset_rgb"] = list(rgb_cfg["dark_offset_rgb"])
            if "saturation_level_rgb" in rgb_cfg:
                params["saturation_level_rgb"] = list(rgb_cfg["saturation_level_rgb"])

    # Optics meta-configuration
    optics = meta.get("_cfg_optics", {}) or {}
    if isinstance(optics, dict) and optics:
        params["psf_model"] = str(optics.get("psf_model", params.get("psf_model", "gaussian")))
        params["airy_first_zero_px"] = float(optics.get("airy_first_zero_px", params.get("airy_first_zero_px", 2.2)))
    
    return params
