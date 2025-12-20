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

# Import from modular components
from newton_rings.imaging_utils import safe_clip01, make_grid, apply_illumination, apply_occlusion, to_uint
from newton_rings.psf import apply_psf_blur
from newton_rings.bayer import rgb_to_bayer_mosaic, demosaic_bilinear
from newton_rings.noise_model import apply_camera_noise, apply_sensor_physics_dn
from newton_rings.camera_profiles import build_camera_response, get_camera_rgb_response
from newton_rings.isp import ISPConfig, linear_rgb_to_srgb_uint8
from newton_rings.light_sources import build_spd
from newton_rings.sensor_fpn import apply_fpn, make_fpn
from newton_rings.core.spectral import (
    gaussian_spectrum_weights,
    spectral_grid,
    compute_coherence_length,
    coherence_decay_factor,
    broadband_interference_intensity,
    broadband_interference_rgb,
)


@dataclass(frozen=True)
class ImageSpec:
    """Image specification for the simulator."""
    height: int
    width: int
    pixel_size_m: float    # Physical size per pixel (meters)
    bit_depth: int = 8     # Output bit depth (8 or 16)
    gamma: float = 1.0     # Gamma correction (1.0 = linear)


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

        xx, yy, dx_m, dy_m, r = make_grid(h, w, float(self.image.pixel_size_m), (cx, cy))

        # Thin film thickness (paraxial approximation).
        Rx = float(params.get("curvature_radius_x_m", R))
        Ry = float(params.get("curvature_radius_y_m", R))
        tilt_x = float(params.get("tilt_x", 0.0))
        tilt_y = float(params.get("tilt_y", 0.0))
        t = t0 + (dx_m * dx_m) / (2.0 * max(Rx, 1e-12)) + (dy_m * dy_m) / (2.0 * max(Ry, 1e-12)) + tilt_x * dx_m + tilt_y * dy_m
        phase_coeff = (4.0 * np.pi * n) * t

        # Intensity scaling parameters
        base = float(params.get("intensity_base", 0.0))
        contrast = float(params.get("intensity_contrast", 1.0))

        # Build wavelength samples + source weights (S(λ))
        if light_mode in ("white", "white_spectrum", "broadband"):
            center = float(params.get("white_center_wavelength_m", wavelength_m))
            fwhm = float(params.get("white_fwhm_m", 2.0e-7))
            num = int(params.get("white_num_samples", 21))
            wl, w_s = spectral_grid(center_m=center, fwhm_m=fwhm, num=num)
            wl_ref = center
        else:
            wl = np.array([float(wavelength_m)], dtype=np.float64)
            w_s = np.array([1.0], dtype=np.float64)
            wl_ref = float(wavelength_m)

        # Ideal interference (L0) in either grayscale or RGB camera mode
        # Uses physically correct incoherent intensity superposition with coherence decay
        if camera_mode in ("rgb", "color", "colour"):
            profile = str(params.get("camera_rgb_profile", "generic_rgb_v1"))
            Q = get_camera_rgb_response(profile=profile, wavelengths_m=wl)
            w_raw = (Q * w_s.reshape(1, -1)).astype(np.float64)
            
            # Use broadband interference with coherence decay
            I_ideal, _coh_meta = broadband_interference_rgb(
                phase_coeff=phase_coeff,
                wavelengths_m=wl,
                weights_rgb=w_raw,
                phi0=phi0,
                visibility=V,
                base=base,
                contrast=contrast,
                use_coherence_decay=True,
                decay_model="gaussian",
                refractive_index=n,
            )
            I_ideal = safe_clip01(I_ideal)
            phi = phase_coeff / max(wl_ref, 1e-12) + phi0
        else:
            # Grayscale mode with coherence decay
            I_ideal, _coh_meta = broadband_interference_intensity(
                phase_coeff=phase_coeff,
                wavelengths_m=wl,
                weights=w_s,
                phi0=phi0,
                visibility=V,
                base=base,
                contrast=contrast,
                use_coherence_decay=True,
                decay_model="gaussian",
                refractive_index=n,
            )
            I_ideal = safe_clip01(I_ideal)
            phi = phase_coeff / max(wl_ref, 1e-12) + phi0

        I = I_ideal.copy()

        # Optional camera color processing (WB/CCM) in linear space
        if camera_mode in ("rgb", "color", "colour"):
            if bool(params.get("camera_apply_wb", True)):
                wb = np.asarray(params.get("camera_wb_rgb", [1.0, 1.0, 1.0]), dtype=np.float64).reshape(1, 1, 3)
                I = safe_clip01(I * wb)
            if bool(params.get("camera_apply_ccm", False)):
                ccm = np.asarray(params.get("camera_ccm", np.eye(3)), dtype=np.float64).reshape(3, 3)
                I = I @ ccm.T
                I = safe_clip01(I)

        # L1: Imaging chain
        if layer.upper() in ("L1", "L2"):
            I = apply_illumination(
                I,
                xx=xx,
                yy=yy,
                vignetting_strength=float(params["vignetting_strength"]),
                gx=float(params["illumination_gx"]),
                gy=float(params["illumination_gy"]),
                radial=float(params["illumination_radial"]),
            )
            I = safe_clip01(I)

            sigma = float(params.get("blur_sigma_px", 0.0))
            psf_model = str(params.get("psf_model", "gaussian"))
            airy_first_zero_px = float(params.get("airy_first_zero_px", 2.2))
            I = apply_psf_blur(I, sigma_px=sigma, psf_model=psf_model, airy_first_zero_px=airy_first_zero_px)

            if bool(params.get("auto_exposure", False)):
                target_mean = float(params.get("target_mean", 0.45))
                max_gain = float(params.get("max_gain", 8.0))
                if I.ndim == 2:
                    m = float(np.mean(I))
                else:
                    m = float(np.mean(0.2126 * I[..., 0] + 0.7152 * I[..., 1] + 0.0722 * I[..., 2]))
                if m > 1e-6:
                    gain = min(max_gain, target_mean / m)
                    I = safe_clip01(I * gain)

        # L2: Camera chain
        if layer.upper() == "L2":
            if I.ndim == 3 and str(params.get("camera_sensor", "none")).lower() in ("bayer", "cfa"):
                pattern = str(params.get("camera_cfa_pattern", "RGGB"))
                demosaic = str(params.get("camera_demosaic", "bilinear")).lower()
                mosaic = rgb_to_bayer_mosaic(I, pattern=pattern)

                ppp_raw = float(params.get("photons_per_pixel", 1000.0))
                rne_raw = float(params.get("read_noise_e", 0.0))
                dko_raw = float(params.get("dark_offset", 0.0))
                sat_raw = float(params.get("saturation_level", 1.0))
                mosaic = apply_camera_noise(
                    mosaic,
                    rng=rng,
                    photons_per_pixel=ppp_raw,
                    read_noise_e=rne_raw,
                    dark_offset=dko_raw,
                    saturation_level=sat_raw,
                )

                if demosaic in ("bilinear", "linear"):
                    I = demosaic_bilinear(mosaic, pattern=pattern)
                else:
                    I = demosaic_bilinear(mosaic, pattern=pattern)

            ppp = params.get("photons_per_pixel_rgb", params.get("photons_per_pixel"))
            rne = params.get("read_noise_e_rgb", params.get("read_noise_e"))
            dko = params.get("dark_offset_rgb", params.get("dark_offset"))
            sat = params.get("saturation_level_rgb", params.get("saturation_level"))

            if not (I.ndim == 3 and str(params.get("camera_sensor", "none")).lower() in ("bayer", "cfa")):
                I = apply_camera_noise(
                    I,
                    rng=rng,
                    photons_per_pixel=ppp,
                    read_noise_e=rne,
                    dark_offset=dko,
                    saturation_level=sat,
                )
            I = apply_occlusion(
                I,
                rng=rng,
                probability=float(params.get("occlusion_probability", 0.0)),
                num_blobs_min=int(params.get("occlusion_num_blobs_min", 0)),
                num_blobs_max=int(params.get("occlusion_num_blobs_max", 0)),
                radius_px_min=int(params.get("occlusion_radius_px_min", 0)),
                radius_px_max=int(params.get("occlusion_radius_px_max", 0)),
            )

        bit_depth = int(self.image.bit_depth)
        if I.ndim == 3 and bit_depth > 8:
            bit_depth = 8
        img_uint = to_uint(I, bit_depth=bit_depth, gamma=float(self.image.gamma))

        maps: Dict[str, np.ndarray] = {}
        if return_maps:
            maps = {
                "t_m": t.astype(np.float32),
                "phi_rad": phi.astype(np.float32),
                "ideal01": I_ideal.astype(np.float32),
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
        xx, yy, dx_m, dy_m, _r = make_grid(h, w, float(self.image.pixel_size_m), (cx, cy))

        Rx = float(params.get("curvature_radius_x_m", R))
        Ry = float(params.get("curvature_radius_y_m", R))
        tilt_x = float(params.get("tilt_x", 0.0))
        tilt_y = float(params.get("tilt_y", 0.0))
        t = t0 + (dx_m * dx_m) / (2.0 * max(Rx, 1e-12)) + (dy_m * dy_m) / (2.0 * max(Ry, 1e-12)) + tilt_x * dx_m + tilt_y * dy_m
        phase_coeff = (4.0 * np.pi * n) * t

        base = float(params.get("intensity_base", 0.0))
        contrast = float(params.get("intensity_contrast", 1.0))

        # --- Spectrum (SPD) ---
        light_cfg = params.get("light_cfg", None) or {"mode": str(params.get("light_mode", "narrowband"))}
        spec_num = int(params.get("spectral_num_samples", params.get("white_num_samples", 21)))
        wl, w_s, spec_meta = build_spd(cfg=light_cfg, fallback_center_m=wavelength_m, num_samples=spec_num, rng=rng)
        if isinstance(spec_meta, dict) and "center_m" in spec_meta:
            try:
                params["wavelength_m"] = float(spec_meta["center_m"])
            except Exception:
                pass
        wl_ref = float(params.get("white_center_wavelength_m", wavelength_m))

        # --- Camera QE (RGB response) ---
        rgb_cfg = params.get("camera_rgb_cfg", None) or {"profile": str(params.get("camera_rgb_profile", "generic_rgb_v1"))}
        if "qe_calibration_mode" not in rgb_cfg:
            rgb_cfg = dict(rgb_cfg)
            rgb_cfg["qe_calibration_mode"] = str(params.get("qe_calibration_mode", "absolute"))
        cam_resp = build_camera_response(rgb_cfg=rgb_cfg, wavelengths_m=wl)
        Q = cam_resp.response_rgb

        w_raw = (Q * w_s.reshape(1, -1)).astype(np.float64)  # (3, N)
        
        # Determine decay model from spectrum shape
        decay_model = "gaussian"
        if isinstance(spec_meta, dict):
            shape = str(spec_meta.get("shape", "gaussian")).lower()
            if shape in ("lorentzian", "lorentz", "cauchy"):
                decay_model = "lorentzian"
        
        # Use physically correct broadband interference with coherence decay
        # This replaces the erroneous coherent amplitude superposition
        I_linear, coh_meta = broadband_interference_rgb(
            phase_coeff=phase_coeff,
            wavelengths_m=wl,
            weights_rgb=w_raw,
            phi0=phi0,
            visibility=V,
            base=base,
            contrast=contrast,
            use_coherence_decay=True,
            decay_model=decay_model,
            refractive_index=n,
        )
        I_linear = safe_clip01(I_linear)
        
        # Store coherence diagnostics in spectrum metadata
        if isinstance(spec_meta, dict):
            spec_meta["coherence_length_m"] = coh_meta.get("coherence_length_m", float("inf"))
            spec_meta["visibility_effective"] = coh_meta.get("visibility_effective_center", V)

        # --- L1 imaging chain ---
        if layer.upper() in ("L1", "L2"):
            I_linear = apply_illumination(
                I_linear,
                xx=xx,
                yy=yy,
                vignetting_strength=float(params.get("vignetting_strength", 0.0)),
                gx=float(params.get("illumination_gx", 0.0)),
                gy=float(params.get("illumination_gy", 0.0)),
                radial=float(params.get("illumination_radial", 0.0)),
            )
            I_linear = safe_clip01(I_linear)

            sigma = float(params.get("blur_sigma_px", 0.0))
            psf_model = str(params.get("psf_model", "gaussian"))
            airy_first_zero_px = float(params.get("airy_first_zero_px", 2.2))
            I_linear = apply_psf_blur(I_linear, sigma_px=sigma, psf_model=psf_model, airy_first_zero_px=airy_first_zero_px)
            I_linear = safe_clip01(I_linear)

            if bool(params.get("auto_exposure", False)):
                target_mean = float(params.get("target_mean", 0.45))
                max_gain = float(params.get("max_gain", 8.0))
                m = float(np.mean(0.2126 * I_linear[..., 0] + 0.7152 * I_linear[..., 1] + 0.0722 * I_linear[..., 2]))
                if m > 1e-6:
                    gain = min(max_gain, target_mean / m)
                    I_linear = safe_clip01(I_linear * gain)

        outputs: Dict[str, np.ndarray] = {}

        # --- L2 sensor + ISP ---
        if layer.upper() == "L2":
            sensor = str(params.get("camera_sensor", "bayer")).lower()
            pattern = str(params.get("camera_cfa_pattern", "RGGB"))
            demosaic = str(params.get("camera_demosaic", "bilinear")).lower()

            adc_bits = int(params.get("raw_bit_depth", params.get("adc_bit_depth", 12)))
            black_level_dn = float(params.get("black_level_dn", 64.0 if adc_bits <= 12 else 256.0))
            gain_e_per_dn = float(params.get("gain_e_per_dn", 1.0))
            full_well_e = float(params.get("full_well_e", (2**adc_bits - 1) * gain_e_per_dn))
            raw_pack_16bit = bool(params.get("raw_pack_16bit", True))

            fpn_enable = bool(params.get("fpn_enable", False))
            instance_id = int(params.get("camera_instance_id", 0))
            if fpn_enable:
                fpn = make_fpn(
                    base_seed=int(params.get("seed_base", 12345)),
                    instance_id=instance_id,
                    h=h,
                    w=w,
                    channels=1,
                    prnu_sigma=float(params.get("fpn_prnu_sigma", 0.01)),
                    dsnu_sigma=float(params.get("fpn_dsnu_sigma", 0.002)),
                    blur_sigma_px=float(params.get("fpn_blur_sigma_px", 8.0)),
                )
            else:
                fpn = None

            if sensor in ("bayer", "cfa"):
                mosaic = rgb_to_bayer_mosaic(I_linear, pattern=pattern)
                mosaic = apply_fpn(mosaic, fpn=fpn)

                dn_q = apply_sensor_physics_dn(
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

                if "raw" in tracks:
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

                dn_lin = dn_q.astype(np.float64) - float(black_level_dn)
                dn_lin = np.clip(dn_lin, 0.0, float((2**adc_bits) - 1))
                e_lin = dn_lin * float(max(gain_e_per_dn, 1e-6))
                sat_e = float(max(full_well_e, 1.0)) * float(np.clip(float(params.get("saturation_level", 1.0)), 0.0, 1.0))
                sat_e = float(max(sat_e, 1.0))
                mosaic01 = np.clip(e_lin / sat_e, 0.0, 1.0)

                if demosaic in ("bilinear", "linear"):
                    rgb_lin = demosaic_bilinear(mosaic01, pattern=pattern)
                else:
                    rgb_lin = demosaic_bilinear(mosaic01, pattern=pattern)
            else:
                rgb_lin = apply_camera_noise(
                    I_linear,
                    rng=rng,
                    photons_per_pixel=params.get("photons_per_pixel_rgb", params.get("photons_per_pixel", 1000.0)),
                    read_noise_e=params.get("read_noise_e_rgb", params.get("read_noise_e", 0.0)),
                    dark_offset=params.get("dark_offset_rgb", params.get("dark_offset", 0.0)),
                    saturation_level=params.get("saturation_level_rgb", params.get("saturation_level", 1.0)),
                )

            if bool(params.get("occlusion_probability", 0.0)) > 0:
                rgb_lin = apply_occlusion(
                    rgb_lin,
                    rng=rng,
                    probability=float(params.get("occlusion_probability", 0.0)),
                    num_blobs_min=int(params.get("occlusion_num_blobs_min", 0)),
                    num_blobs_max=int(params.get("occlusion_num_blobs_max", 0)),
                    radius_px_min=int(params.get("occlusion_radius_px_min", 0)),
                    radius_px_max=int(params.get("occlusion_radius_px_max", 0)),
                )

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
                    rgb01_linear=safe_clip01(rgb_lin),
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
                "spectrum_meta": np.array([0.0], dtype=np.float32),
            }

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
