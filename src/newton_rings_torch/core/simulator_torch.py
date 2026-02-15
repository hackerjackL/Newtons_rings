from dataclasses import dataclass
from typing import Dict, Tuple, Union
import torch
import numpy as np

from ..core.imaging_utils_torch import safe_clip01, make_grid, apply_illumination, apply_occlusion, to_uint
from ..core.psf_torch import apply_psf_blur
from ..bayer_torch import rgb_to_bayer_mosaic, demosaic_bilinear
from ..noise_model_torch import apply_camera_noise, apply_sensor_physics_dn
from newton_rings_torch.camera_profiles import build_camera_response, get_camera_rgb_response
from ..isp_torch import ISPConfig, linear_rgb_to_srgb_uint8
from ..light_sources_torch import build_spd
from ..core.spectral_torch import broadband_interference_intensity, broadband_interference_rgb


@dataclass(frozen=True)
class ImageSpec:
    height: int
    width: int
    pixel_size_m: float
    bit_depth: int = 8
    gamma: float = 1.0


class NewtonRingsSimulatorTorch:
    def __init__(self, image: ImageSpec, device: str = "cpu", dtype: torch.dtype = torch.float64, compile: bool = False):
        self.image = image
        self.device = torch.device(device)
        self.dtype = dtype
        self._resp_cache = {}
        self._grid_cache = {}  # Cache for coordinate grids
        
        # JIT Compilation
        # We compile the static computational cores. 
        # Dynamic control flow (like checking params keys) stays in python.
        self.compile = compile
        
        # Core functions to compile
        # Note: broadband_interference_rgb has a loop inside (chunked). 
        # torch.compile handles loops well.
        
        if self.compile:
            # We compile the heavy lifting functions
            # mode="reduce-overhead" is good for small batches, "max-autotune" for large.
            # "default" is safest.
            self._spectral_rgb = torch.compile(broadband_interference_rgb, mode="default")
            self._spectral_mono = torch.compile(broadband_interference_intensity, mode="default")
            self._demosaic = torch.compile(demosaic_bilinear, mode="default")
            self._psf = torch.compile(apply_psf_blur, mode="default")
            # We can also compile apply_illumination, etc.
        else:
            self._spectral_rgb = broadband_interference_rgb
            self._spectral_mono = broadband_interference_intensity
            self._demosaic = demosaic_bilinear
            self._psf = apply_psf_blur

    def _get_param_tensor(self, params: Dict, key: str, default=0.0) -> torch.Tensor:
        """Helper to get a parameter as a tensor (scalar or batched) on device."""
        val = params.get(key, default)
        return torch.as_tensor(val, dtype=self.dtype, device=self.device)

    def _get_scalar_param(self, params: Dict, key: str, default=0.0) -> float:
        """Helper for params that must be scalar (like image dims or discrete modes)."""
        val = params.get(key, default)
        if isinstance(val, torch.Tensor):
            return float(val.view(-1)[0].item())
        return float(val)

    def _get_grid(self, h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get or create cached coordinate grid (xx, yy)."""
        key = (h, w, self.device)
        if key in self._grid_cache:
            return self._grid_cache[key]
        
        # Create base grid
        yy = torch.arange(0, h, dtype=torch.float64, device=self.device).view(1, h, 1).expand(1, h, w)
        xx = torch.arange(0, w, dtype=torch.float64, device=self.device).view(1, 1, w).expand(1, h, w)
        
        self._grid_cache[key] = (xx, yy)
        return xx, yy

    def render(self, params: Dict, rng: torch.Generator, layer: str = "L2", return_maps: bool = False) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Physics Assertions
        assert float(params.get("wavelength_m", 1.0)) > 0, "wavelength_m must be positive"
        assert float(params.get("curvature_radius_m", 1.0)) > 0, "curvature_radius_m must be positive"
        
        # ... (Same render logic but using compiled functions) ...
        # Since render calls render_tracks logic mostly, let's look at render_tracks.
        # But render() is distinct entry point.
        # To avoid code duplication, we should update both.
        
        # NOTE: For brevity in this diff, I will focus on updating the calls to the compiled functions.
        # The logic remains identical to previous step, just replacing direct calls with self._func calls.
        
        h, w = int(self.image.height), int(self.image.width)
        cx_shift = self._get_param_tensor(params, "center_dx_px", 0.0)
        cy_shift = self._get_param_tensor(params, "center_dy_px", 0.0)
        cx = (w - 1) / 2.0 + cx_shift
        cy = (h - 1) / 2.0 + cy_shift
        center_xy = torch.stack([cx, cy], dim=-1)
        
        # Optimized Grid Generation (Cached)
        xx, yy = self._get_grid(h, w)
        
        pixel_size = self._get_param_tensor(params, "pixel_size_m", float(self.image.pixel_size_m))
        if pixel_size.ndim > 0:
            pixel_size = pixel_size.view(-1, 1, 1)

        # Scalar logic for render() (mostly non-batched)
        dx_m = (xx - cx) * pixel_size
        dy_m = (yy - cy) * pixel_size
        
        wavelength_m = self._get_param_tensor(params, "wavelength_m")
        n = self._get_param_tensor(params, "refractive_index")
        R = self._get_param_tensor(params, "curvature_radius_m")
        Rx = self._get_param_tensor(params, "curvature_radius_x_m", R)
        Ry = self._get_param_tensor(params, "curvature_radius_y_m", R)
        t0 = self._get_param_tensor(params, "t0_m")
        phi0 = self._get_param_tensor(params, "phase_offset_rad")
        V = self._get_param_tensor(params, "visibility")
        tilt_x = self._get_param_tensor(params, "tilt_x", 0.0)
        tilt_y = self._get_param_tensor(params, "tilt_y", 0.0)
        
        def _view(t): return t.view(-1, 1, 1) if t.ndim > 0 else t
        Rx, Ry, t0 = _view(Rx), _view(Ry), _view(t0)
        tilt_x, tilt_y = _view(tilt_x), _view(tilt_y)
        
        t = t0 + (dx_m * dx_m) / (2.0 * torch.clamp(Rx, min=1e-12)) + (dy_m * dy_m) / (2.0 * torch.clamp(Ry, min=1e-12)) + tilt_x * dx_m + tilt_y * dy_m
        phase_coeff = (4.0 * torch.pi * _view(n)) * t
        
        base = self._get_param_tensor(params, "intensity_base", 0.0)
        contrast = self._get_param_tensor(params, "intensity_contrast", 1.0)
        
        camera_mode = str(params.get("camera_mode", "gray")).lower()
        light_mode = str(params.get("light_mode", "narrowband")).lower()
        
        if camera_mode in ("rgb", "color", "colour"):
             profile = str(params.get("camera_rgb_profile", "generic_rgb_v1"))
             wl_scalar = self._get_scalar_param(params, "wavelength_m")
             if light_mode in ("white", "white_spectrum", "broadband"):
                 center = self._get_scalar_param(params, "white_center_wavelength_m", wl_scalar)
                 fwhm = self._get_scalar_param(params, "white_fwhm_m", 2.0e-7)
                 num = int(self._get_scalar_param(params, "white_num_samples", 21))
                 wl_vec = torch.linspace(center - 3.0 * _fwhm_to_sigma(fwhm), center + 3.0 * _fwhm_to_sigma(fwhm), steps=num, dtype=self.dtype, device=self.device)
                 weights = torch.exp(-0.5 * ((wl_vec - center) / _fwhm_to_sigma(fwhm)) ** 2)
                 weights = torch.clamp(weights, min=0.0)
                 weights = weights / (torch.sum(weights) + 1e-12)
             else:
                 wl_vec = wavelength_m.view(-1) if wavelength_m.ndim > 0 else wavelength_m.view(1)
                 if wl_vec.numel() > 1:
                     if torch.allclose(wl_vec, wl_vec[0]): wl_vec = wl_vec[0:1]
                     else: wl_vec = wl_vec[0:1] 
                 weights = torch.tensor([1.0], dtype=self.dtype, device=self.device)

             Q_np = get_camera_rgb_response(profile=profile, wavelengths_m=wl_vec.cpu().numpy())
             Q = torch.as_tensor(Q_np, dtype=self.dtype, device=self.device)
             w_raw = (Q * weights.view(1, -1))
             
             # Call Compiled
             I_ideal, _ = self._spectral_rgb(phase_coeff=phase_coeff, wavelengths_m=wl_vec, weights_rgb=w_raw, phi0=phi0, visibility=V, base=base, contrast=contrast, use_coherence_decay=True, decay_model="gaussian", refractive_index=n)
             I_ideal = torch.clamp(I_ideal, min=0.0)
             phi = phase_coeff / torch.clamp(wavelength_m.view(-1, 1, 1), min=1e-12) + _view(phi0)
             
        else:
             wl_scalar = self._get_scalar_param(params, "wavelength_m")
             if light_mode in ("white", "white_spectrum", "broadband"):
                 center = self._get_scalar_param(params, "white_center_wavelength_m", wl_scalar)
                 fwhm = self._get_scalar_param(params, "white_fwhm_m", 2.0e-7)
                 num = int(self._get_scalar_param(params, "white_num_samples", 21))
                 wl_vec = torch.linspace(center - 3.0 * _fwhm_to_sigma(fwhm), center + 3.0 * _fwhm_to_sigma(fwhm), steps=num, dtype=self.dtype, device=self.device)
                 weights = torch.exp(-0.5 * ((wl_vec - center) / _fwhm_to_sigma(fwhm)) ** 2)
             else:
                 wl_vec = wavelength_m.view(-1) if wavelength_m.ndim > 0 else wavelength_m.view(1)
                 if wl_vec.numel() > 1: wl_vec = wl_vec[0:1]
                 weights = torch.tensor([1.0], dtype=self.dtype, device=self.device)
                 
             # Call Compiled
             I_ideal, _ = self._spectral_mono(phase_coeff=phase_coeff, wavelengths_m=wl_vec, weights=weights, phi0=phi0, visibility=V, base=base, contrast=contrast, use_coherence_decay=True, decay_model="gaussian", refractive_index=n)
             I_ideal = torch.clamp(I_ideal, min=0.0)
             phi = phase_coeff / torch.clamp(wavelength_m.view(-1, 1, 1), min=1e-12) + _view(phi0)

        I = I_ideal.clone()
        if layer.upper() in ("L1", "L2"):
            vig = self._get_param_tensor(params, "vignetting_strength", 0.0)
            gx = self._get_param_tensor(params, "illumination_gx", 0.0)
            gy = self._get_param_tensor(params, "illumination_gy", 0.0)
            rad = self._get_param_tensor(params, "illumination_radial", 0.0)
            I = apply_illumination(I, xx=xx, yy=yy, vignetting_strength=vig, gx=gx, gy=gy, radial=rad)
            I = torch.clamp(I, min=0.0)
            
            sigma = self._get_param_tensor(params, "blur_sigma_px", 0.0)
            psf_model = str(params.get("psf_model", "gaussian"))
            airy_r0 = self._get_param_tensor(params, "airy_first_zero_px", 2.2)
            
            # Call Compiled
            I = self._psf(I, sigma_px=sigma, psf_model=psf_model, airy_first_zero_px=airy_r0)
            I = torch.clamp(I, min=0.0)
            
            if bool(self._get_scalar_param(params, "auto_exposure", False)):
                target = self._get_param_tensor(params, "target_mean", 0.45)
                max_g = self._get_param_tensor(params, "max_gain", 8.0)
                if I.ndim == 3: m = torch.mean(I, dim=(1, 2), keepdim=True)
                elif I.ndim == 4:
                    lum = 0.2126 * I[..., 0] + 0.7152 * I[..., 1] + 0.0722 * I[..., 2]
                    m = torch.mean(lum, dim=(1, 2), keepdim=True).unsqueeze(-1)
                else: m = torch.mean(I)
                
                if target.ndim > 0:
                    shape = [-1] + [1] * (I.ndim - 1)
                    target = target.view(*shape)
                    max_g = max_g.view(*shape)
                    
                gain = target / torch.clamp(m, min=1e-6)
                gain = torch.minimum(gain, max_g)
                I = safe_clip01(I * gain)

        if layer.upper() == "L2":
            sensor = str(params.get("camera_sensor", "none")).lower()
            if I.ndim == 4 and sensor in ("bayer", "cfa"):
                pattern = str(params.get("camera_cfa_pattern", "RGGB"))
                demosaic = str(params.get("camera_demosaic", "bilinear")).lower()
                mosaic = rgb_to_bayer_mosaic(I, pattern=pattern)
                ppp = self._get_param_tensor(params, "photons_per_pixel", 1000.0)
                rne = self._get_param_tensor(params, "read_noise_e", 0.0)
                dko = self._get_param_tensor(params, "dark_offset", 0.0)
                sat = self._get_param_tensor(params, "saturation_level", 1.0)
                mosaic = apply_camera_noise(mosaic, rng=rng, photons_per_pixel=ppp, read_noise_e=rne, dark_offset=dko, saturation_level=sat)
                
                # Call Compiled
                I = self._demosaic(mosaic, pattern=pattern)
            else:
                ppp = self._get_param_tensor(params, "photons_per_pixel_rgb", params.get("photons_per_pixel", 1000.0))
                rne = self._get_param_tensor(params, "read_noise_e_rgb", params.get("read_noise_e", 0.0))
                dko = self._get_param_tensor(params, "dark_offset_rgb", params.get("dark_offset", 0.0))
                sat = self._get_param_tensor(params, "saturation_level_rgb", params.get("saturation_level", 1.0))
                I = apply_camera_noise(I, rng=rng, photons_per_pixel=ppp, read_noise_e=rne, dark_offset=dko, saturation_level=sat)
            occ_prob = self._get_scalar_param(params, "occlusion_probability", 0.0)
            I = apply_occlusion(I, rng=rng, probability=occ_prob, num_blobs_min=int(params.get("occlusion_num_blobs_min", 0)), num_blobs_max=int(params.get("occlusion_num_blobs_max", 0)), radius_px_min=int(params.get("occlusion_radius_px_min", 0)), radius_px_max=int(params.get("occlusion_radius_px_max", 0)))

        bit_depth = int(self.image.bit_depth)
        if I.ndim >= 3 and I.shape[-1] == 3 and bit_depth > 8: bit_depth = 8
        img_uint = to_uint(I, bit_depth=bit_depth, gamma=float(self.image.gamma))
        maps = {}
        if return_maps: maps = {"t_m": t.to(torch.float32), "phi_rad": phi.to(torch.float32), "ideal01": I_ideal.to(torch.float32)}
        return img_uint, maps

    def render_tracks(self, params: Dict, rng: torch.Generator, tracks: Tuple[str, ...] = ("raw", "srgb"), layer: str = "L2", return_maps: bool = False) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        # Physics Assertions
        assert float(self.image.pixel_size_m) > 0, "pixel_size_m must be positive"
        # Note: In batch mode, params values are tensors. We check min value.
        wl = params.get("wavelength_m")
        if isinstance(wl, torch.Tensor):
            assert wl.min() > 0, "wavelength_m must be positive"
        
        h, w = int(self.image.height), int(self.image.width)
        cx_shift = self._get_param_tensor(params, "center_dx_px", 0.0)
        cy_shift = self._get_param_tensor(params, "center_dy_px", 0.0)
        cx = (w - 1) / 2.0 + cx_shift
        cy = (h - 1) / 2.0 + cy_shift
        
        # Optimized Grid Generation (Cached)
        xx, yy = self._get_grid(h, w)
        
        # Reshape centers for broadcasting: (B, 1, 1)
        def _view(t): return t.view(-1, 1, 1) if t.ndim > 0 else t
        cx, cy = _view(cx), _view(cy)
        
        pixel_size = self._get_param_tensor(params, "pixel_size_m", float(self.image.pixel_size_m))
        if pixel_size.ndim > 0:
            pixel_size = pixel_size.view(-1, 1, 1)
            
        dx_m = (xx - cx) * pixel_size
        dy_m = (yy - cy) * pixel_size
        
        wavelength_m = self._get_param_tensor(params, "wavelength_m")
        n = self._get_param_tensor(params, "refractive_index")
        R = self._get_param_tensor(params, "curvature_radius_m")
        Rx = self._get_param_tensor(params, "curvature_radius_x_m", R)
        Ry = self._get_param_tensor(params, "curvature_radius_y_m", R)
        t0 = self._get_param_tensor(params, "t0_m")
        phi0 = self._get_param_tensor(params, "phase_offset_rad")
        V = self._get_param_tensor(params, "visibility")
        tilt_x = self._get_param_tensor(params, "tilt_x", 0.0)
        tilt_y = self._get_param_tensor(params, "tilt_y", 0.0)
        
        Rx, Ry, t0 = _view(Rx), _view(Ry), _view(t0)
        tilt_x, tilt_y = _view(tilt_x), _view(tilt_y)
        
        t = t0 + (dx_m * dx_m) / (2.0 * torch.clamp(Rx, min=1e-12)) + (dy_m * dy_m) / (2.0 * torch.clamp(Ry, min=1e-12)) + tilt_x * dx_m + tilt_y * dy_m
        phase_coeff = (4.0 * torch.pi * _view(n)) * t
        
        base = self._get_param_tensor(params, "intensity_base", 0.0)
        contrast = self._get_param_tensor(params, "intensity_contrast", 1.0)
        
        # DEBUG
        # print(f"DEBUG_SIM: camera_mode={cam_mode_debug}, light_mode={light_mode_debug}")

        camera_mode = str(params.get("camera_mode", "gray")).lower()
        light_mode = str(params.get("light_mode", "narrowband")).lower()
        
        if camera_mode in ("rgb", "color", "colour"):
            light_cfg = params.get("light_cfg", None) or {"mode": str(params.get("light_mode", "narrowband"))}
            spec_num = int(self._get_scalar_param(params, "spectral_num_samples", self._get_scalar_param(params, "white_num_samples", 21)))
            wl_scalar = self._get_scalar_param(params, "wavelength_m")
            wl, w_s, spec_meta = build_spd(cfg=light_cfg, fallback_center_m=wl_scalar, num_samples=spec_num, rng=rng, device=self.device)
            
            rgb_cfg = params.get("camera_rgb_cfg", None) or {"profile": str(params.get("camera_rgb_profile", "generic_rgb_v1"))}
            # Ensure we use the resolved profile string, not the list from config
            rgb_cfg = dict(rgb_cfg)
            if "camera_rgb_profile" in params:
                rgb_cfg["profile"] = str(params["camera_rgb_profile"])
                
            if "qe_calibration_mode" not in rgb_cfg:
                rgb_cfg["qe_calibration_mode"] = str(params.get("qe_calibration_mode", "absolute"))
                
            key = (rgb_cfg.get("profile", "generic_rgb_v1"), tuple(np.round(wl.cpu().numpy(), 12).tolist()))
            if key in self._resp_cache:
                cam_resp, Q = self._resp_cache[key]
            else:
                cam_resp = build_camera_response(rgb_cfg=rgb_cfg, wavelengths_m=wl.cpu().numpy())
                Q = torch.from_numpy(cam_resp.response_rgb).to(self.dtype).to(self.device)
                self._resp_cache[key] = (cam_resp, Q)
                
            w_raw = (Q * w_s.view(1, -1))
            
            # Call Compiled
            I_linear, _ = self._spectral_rgb(phase_coeff=phase_coeff, wavelengths_m=wl, weights_rgb=w_raw, phi0=phi0, visibility=V, base=base, contrast=contrast, use_coherence_decay=True, decay_model="gaussian", refractive_index=n)
            I_linear = torch.clamp(I_linear, min=0.0)
            phi = phase_coeff / torch.clamp(wavelength_m.view(-1, 1, 1), min=1e-12) + _view(phi0)
            
        else:
             wl_scalar = self._get_scalar_param(params, "wavelength_m")
             if light_mode in ("white", "white_spectrum", "broadband"):
                 center = self._get_scalar_param(params, "white_center_wavelength_m", wl_scalar)
                 fwhm = self._get_scalar_param(params, "white_fwhm_m", 2.0e-7)
                 num = int(self._get_scalar_param(params, "white_num_samples", 21))
                 wl_vec = torch.linspace(center - 3.0 * _fwhm_to_sigma(fwhm), center + 3.0 * _fwhm_to_sigma(fwhm), steps=num, dtype=self.dtype, device=self.device)
                 weights = torch.exp(-0.5 * ((wl_vec - center) / _fwhm_to_sigma(fwhm)) ** 2)
             else:
                 wl_vec = wavelength_m.view(-1) if wavelength_m.ndim > 0 else wavelength_m.view(1)
                 if wl_vec.numel() > 1: wl_vec = wl_vec[0:1]
                 weights = torch.tensor([1.0], dtype=self.dtype, device=self.device)
                 
             # Call Compiled
             I_linear, _ = self._spectral_mono(phase_coeff=phase_coeff, wavelengths_m=wl_vec, weights=weights, phi0=phi0, visibility=V, base=base, contrast=contrast, use_coherence_decay=True, decay_model="gaussian", refractive_index=n)
             I_linear = torch.clamp(I_linear, min=0.0)
             phi = phase_coeff / torch.clamp(wavelength_m.view(-1, 1, 1), min=1e-12) + _view(phi0)
             
             # Dummy spec_meta for mono
             spec_meta = {"mode": light_mode}
             cam_resp = type('obj', (object,), {'profile_id': 'mono', 'source': 'none', 'sha256': 'none'})
             rgb_cfg = {} # Dummy
        
        if layer.upper() in ("L1", "L2"):
            vig = self._get_param_tensor(params, "vignetting_strength", 0.0)
            gx = self._get_param_tensor(params, "illumination_gx", 0.0)
            gy = self._get_param_tensor(params, "illumination_gy", 0.0)
            rad = self._get_param_tensor(params, "illumination_radial", 0.0)
            I_linear = apply_illumination(I_linear, xx=xx, yy=yy, vignetting_strength=vig, gx=gx, gy=gy, radial=rad)
            I_linear = torch.clamp(I_linear, min=0.0)
            
            # Chromatic Aberration: Scale blur sigma by wavelength deviation
            # Assume sigma is defined at 550nm (green)
            # Simple model: sigma(lambda) = sigma_0 * (1 + C * |lambda - 550nm|)
            # Or physical: Blue light focuses closer (more blur if focus is at green), Red further.
            # Let's use a simple V-shape centered at 550nm.
            
            # Wavelength map might be (B, 1, 1) or scalar
            wl_ref = 550.0e-9
            # Coefficient of CA: 0.5 means 50% more blur at 400nm/700nm compared to 550nm
            ca_coeff = 2.0 
            
            # Ensure wavelength_m is broadcastable
            wl_map = self._get_param_tensor(params, "wavelength_m")
            if wl_map.ndim == 0: wl_map = wl_map.view(1, 1, 1)
            elif wl_map.ndim == 1: wl_map = wl_map.view(-1, 1, 1)
            
            # Deviation ratio
            dev = torch.abs(wl_map - wl_ref) / wl_ref
            ca_factor = 1.0 + ca_coeff * dev
            
            sigma = self._get_param_tensor(params, "blur_sigma_px", 0.0)
            # Fix: Ensure sigma is (B, 1, 1) before multiplying with ca_factor (B, 1, 1)
            if sigma.ndim == 1:
                sigma = sigma.view(-1, 1, 1)
            elif sigma.ndim == 0:
                sigma = sigma.view(1, 1, 1)
                
            # Apply CA factor
            sigma = sigma * ca_factor
            
            psf_model = str(params.get("psf_model", "gaussian"))
            airy_r0 = self._get_param_tensor(params, "airy_first_zero_px", 2.2)
            
            # Call Compiled
            I_linear = self._psf(I_linear, sigma_px=sigma, psf_model=psf_model, airy_first_zero_px=airy_r0)
            I_linear = torch.clamp(I_linear, min=0.0)
            
            if bool(self._get_scalar_param(params, "auto_exposure", False)):
                target = self._get_param_tensor(params, "target_mean", 0.45)
                max_g = self._get_param_tensor(params, "max_gain", 8.0)
                m = torch.mean(0.2126 * I_linear[..., 0] + 0.7152 * I_linear[..., 1] + 0.0722 * I_linear[..., 2], dim=(-1, -2), keepdim=True).unsqueeze(-1)
                
                if target.ndim > 0:
                    shape = [-1] + [1] * (I_linear.ndim - 1)
                    target = target.view(*shape)
                    max_g = max_g.view(*shape)
                    
                gain = target / torch.clamp(m, min=1e-6)
                gain = torch.minimum(gain, max_g)
                I_linear = safe_clip01(I_linear * gain)
        
        outputs = {}
        if layer.upper() == "L2":
            sensor = str(params.get("camera_sensor", "bayer")).lower()
            pattern = str(params.get("camera_cfa_pattern", "RGGB"))
            demosaic = str(params.get("camera_demosaic", "bilinear")).lower()
            adc_bits = self._get_param_tensor(params, "adc_bit_depth", 12)
            adc_bits_s = int(self._get_scalar_param(params, "adc_bit_depth", 12))
            bl_s = float(self._get_scalar_param(params, "black_level_dn", 64.0 if adc_bits_s <= 12 else 256.0))
            gain_s = float(self._get_scalar_param(params, "gain_e_per_dn", 1.0))
            fw_s = float(self._get_scalar_param(params, "full_well_e", (2 ** adc_bits_s - 1) * gain_s))
            bl = self._get_param_tensor(params, "black_level_dn", bl_s)
            gain_e = self._get_param_tensor(params, "gain_e_per_dn", gain_s)
            fw = self._get_param_tensor(params, "full_well_e", fw_s)
            
            is_rgb = ((I_linear.ndim == 4 and I_linear.shape[-1] == 3) or (I_linear.ndim == 3 and I_linear.shape[-1] == 3))
            if sensor in ("bayer", "cfa") and is_rgb:
                mosaic = rgb_to_bayer_mosaic(I_linear, pattern=pattern)
                ppp = self._get_param_tensor(params, "photons_per_pixel", 1000.0)
                rne = self._get_param_tensor(params, "read_noise_e", 0.0)
                dko = self._get_param_tensor(params, "dark_offset", 0.0)
                sat = self._get_param_tensor(params, "saturation_level", 1.0)
                dn_q = apply_sensor_physics_dn(mosaic, rng=rng, exposure_e_at_1=ppp, read_noise_e=rne, dark_offset_frac=dko, full_well_e=fw, saturation_level=sat, gain_e_per_dn=gain_e, black_level_dn=bl, adc_bit_depth=adc_bits)
                
                # Raw output logic (kept same)
                if "raw" in tracks:
                    raw_pack = bool(self._get_scalar_param(params, "raw_pack_16bit", False))
                    shift = int(max(0, 16 - int(adc_bits_s)))
                    raw_uint = dn_q.to(torch.uint16)
                    if raw_uint.ndim == 4 or (raw_uint.ndim == 3 and raw_uint.shape[-1] == 3):
                        raise ValueError(f"RAW must be Bayer mosaic (H,W) or batched (B,H,W). Got shape={tuple(raw_uint.shape)}")
                    if raw_pack and shift > 0:
                        raw_uint = (raw_uint.to(torch.int32) << shift).to(torch.uint16)
                    outputs["raw"] = raw_uint
                    outputs.setdefault("_meta", {})
                    outputs["_meta"]["raw_adc_bit_depth"] = adc_bits_s
                    outputs["_meta"]["raw_black_level_dn"] = bl_s
                    outputs["_meta"]["raw_gain_e_per_dn"] = gain_s
                    outputs["_meta"]["raw_full_well_e"] = fw_s
                    outputs["_meta"]["raw_pack_16bit"] = raw_pack
                    outputs["_meta"]["raw_pack_shift"] = shift
                
                # Convert back to linear electrons for demosaic (Standard pipeline)
                dn_lin = dn_q.to(torch.float64) - _bcast(dn_q, bl)
                dn_lin = torch.clamp(dn_lin, 0.0, float((2 ** adc_bits_s) - 1))
                e_lin = dn_lin * _bcast(dn_lin, gain_e)
                sat_e_val = fw * torch.clamp(sat, 0.0, 1.0)
                sat_e_val = torch.clamp(sat_e_val, min=1.0)
                mosaic01 = torch.clamp(e_lin / _bcast(e_lin, sat_e_val), 0.0, 1.0)
                
                # Call Compiled
                rgb_lin = self._demosaic(mosaic01, pattern=pattern)
            else:
                # Unified Physics for Non-Bayer (sCMOS/Gray/RGB)
                # Use the same apply_sensor_physics_dn to ensure gain/offset are applied correctly
                ppp = self._get_param_tensor(params, "photons_per_pixel_rgb", params.get("photons_per_pixel", 1000.0))
                rne = self._get_param_tensor(params, "read_noise_e_rgb", params.get("read_noise_e", 0.0))
                dko = self._get_param_tensor(params, "dark_offset_rgb", params.get("dark_offset", 0.0))
                sat = self._get_param_tensor(params, "saturation_level_rgb", params.get("saturation_level", 1.0))
                
                dn_q = apply_sensor_physics_dn(I_linear, rng=rng, exposure_e_at_1=ppp, read_noise_e=rne, dark_offset_frac=dko, full_well_e=fw, saturation_level=sat, gain_e_per_dn=gain_e, black_level_dn=bl, adc_bit_depth=adc_bits)
                
                # Normalize DN to [0, 1] for ISP/Gamma
                # Max DN is 2^bits - 1
                max_dn = float((2 ** adc_bits_s) - 1)
                
                # We normalize by max_dn (mapping full range to 0-1)
                # Note: Black level is part of the signal now.
                # If we want "linear light" for ISP, we should subtract black level.
                # But to_uint typically expects 0-1 intensity.
                # Let's subtract black level to be clean.
                dn_lin = dn_q.to(torch.float64) - _bcast(dn_q, bl)
                dn_lin = torch.clamp(dn_lin, 0.0, max_dn)
                # Normalize to 0-1 relative to Full Well (or just Max DN?)
                # Usually ISP expects 0-1 where 1 is clipping.
                # Since we simulated Full Well saturation, Max DN corresponds to Full Well.
                # So dividing by Max DN is correct.
                # However, dn_q is integer.
                rgb_lin = dn_lin / max_dn
                
                # --- Auto-Exposure / Digital Gain (New) ---
                # Real cameras don't just output raw divided by max_dn.
                # They apply digital gain to make the image look bright.
                # We target 98th percentile to map to 0.9 (keep some headroom).
                # But we must respect "saturation" (1.0).
                
                # Calculate percentile for auto-exposure
                # This is "Digital Gain" in ISP.
                # We compute it per image in batch? Yes.
                # But quantile on GPU for batch is tricky.
                # Use max or mean + std?
                # Simple AE: Map max (98%) to 0.9.
                
                if bool(self._get_scalar_param(params, "isp_auto_exposure", True)):
                    # Compute 98th percentile per image
                    # Robust AE: Use quantile instead of max to avoid hot pixel issues.
                    target_level = 0.9
                    
                    # Subsample to avoid "quantile() input tensor is too large" error and speed up.
                    # 4x4 subsampling is enough for statistical robustness.
                    if rgb_lin.ndim >= 3:
                        # Take every 4th pixel in H and W
                        sub = rgb_lin[..., ::4, ::4]
                        # Flatten H, W, C dimensions
                        flat = sub.reshape(sub.shape[0], -1)
                        # p98 shape: (B, 1, 1, 1) or (B, 1, 1)
                        p98 = torch.quantile(flat, 0.98, dim=1)
                        
                        # Reshape for broadcasting
                        for _ in range(rgb_lin.ndim - 1):
                            p98 = p98.unsqueeze(-1)
                    else:
                        p98 = torch.max(rgb_lin)
                        
                    # Prevent div by zero
                    p98 = torch.clamp(p98, min=1e-6)
                    ae_gain = target_level / p98
                    
                    # Clamp gain to reasonable limits (e.g. 1.0 to 64.0)
                    ae_gain = torch.clamp(ae_gain, 1.0, 64.0)
                    
                    rgb_lin = rgb_lin * ae_gain
                    rgb_lin = safe_clip01(rgb_lin)
                
                # Raw output logic for non-Bayer
                if "raw" in tracks:
                    raw_pack = bool(self._get_scalar_param(params, "raw_pack_16bit", False))
                    shift = int(max(0, 16 - int(adc_bits_s)))
                    raw_uint = dn_q.to(torch.uint16)
                    if raw_pack and shift > 0:
                        raw_uint = (raw_uint.to(torch.int32) << shift).to(torch.uint16)
                    outputs["raw"] = raw_uint
                    outputs.setdefault("_meta", {})
                    outputs["_meta"]["raw_adc_bit_depth"] = adc_bits_s
                    outputs["_meta"]["raw_black_level_dn"] = bl_s
                    outputs["_meta"]["raw_gain_e_per_dn"] = gain_s
                    outputs["_meta"]["raw_full_well_e"] = fw_s
                    outputs["_meta"]["raw_pack_16bit"] = raw_pack
                    outputs["_meta"]["raw_pack_shift"] = shift
                
            if "srgb" in tracks:
                isp_cfg = params.get("isp_cfg", {}) or {}
                isp = ISPConfig(enable=bool(isp_cfg.get("enable", True)), tone_curve=str(isp_cfg.get("tone_curve", "gamma")), gamma=float(isp_cfg.get("gamma", 2.2)), sharpen_sigma_px=float(isp_cfg.get("sharpen_sigma_px", 0.0)), sharpen_amount=float(isp_cfg.get("sharpen_amount", 0.0)), jpeg_roundtrip=bool(isp_cfg.get("jpeg_roundtrip", False)), jpeg_quality=int(isp_cfg.get("jpeg_quality", 95)))
                wb_rgb = self._get_param_tensor(params, "camera_wb_rgb", [1.0, 1.0, 1.0])
                ccm_val = params.get("isp_ccm", None)
                if ccm_val is None:
                    ccm = self._get_param_tensor(params, "camera_ccm", torch.eye(3))
                else:
                    ccm = torch.as_tensor(ccm_val, dtype=self.dtype, device=self.device)
                
                # DEBUG CCM
                # if "white" in light_mode:
                #    print(f"DEBUG: Applying CCM: {ccm}")
                
                if rgb_lin.ndim == 3:
                    rgb_lin_3c = rgb_lin.unsqueeze(-1).expand(-1, -1, -1, 3)
                else:
                    rgb_lin_3c = rgb_lin
                
                srgb_uint8 = linear_rgb_to_srgb_uint8(rgb01_linear=safe_clip01(rgb_lin_3c), wb_rgb=wb_rgb, apply_wb=bool(self._get_scalar_param(params, "camera_apply_wb", True)), ccm=ccm, apply_ccm=bool(self._get_scalar_param(params, "camera_apply_ccm", False)), isp=isp)
                
                outputs["srgb"] = srgb_uint8

        maps = {}
        if return_maps:
            maps = {"t_m": t.to(torch.float32), "phi_rad": (phase_coeff / max(float(wl_scalar), 1e-12) + _view(phi0)).to(torch.float32), "ideal_rgb01": I_linear.to(torch.float32), "spectrum_meta": torch.tensor([0.0], dtype=torch.float32)}
            
        outputs.setdefault("_meta", {})
        outputs["_meta"]["light_spectrum"] = spec_meta
        outputs["_meta"]["camera_response_id"] = cam_resp.profile_id
        outputs["_meta"]["camera_response_source"] = cam_resp.source
        outputs["_meta"]["camera_response_sha256"] = cam_resp.sha256
        outputs["_meta"]["qe_calibration_mode"] = str(rgb_cfg.get("qe_calibration_mode", "absolute"))
        
        return outputs, maps


def _fwhm_to_sigma(fwhm: float) -> float:
    return float(fwhm) / (2.0 * np.sqrt(2.0 * np.log(2.0)) + 1e-12)

def _bcast(ref: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if v.ndim == 1 and ref.shape[0] == v.shape[0]:
        shape = [v.shape[0]] + [1] * (ref.ndim - 1)
        return v.view(*shape)
    return v
