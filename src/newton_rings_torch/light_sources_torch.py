import torch
from typing import Dict, Tuple, Any, Optional
import numpy as np


def _gaussian(x: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
    s = float(max(sigma, 1e-12))
    return torch.exp(-0.5 * ((x - float(mu)) / s) ** 2)


def _fwhm_to_sigma(fwhm: float) -> float:
    return float(fwhm) / (2.0 * np.sqrt(2.0 * np.log(2.0)) + 1e-12)


def spectral_grid_uniform(wl_min_m: float, wl_max_m: float, num: int, device=None) -> torch.Tensor:
    num = int(max(3, num))
    return torch.linspace(float(wl_min_m), float(wl_max_m), steps=num, dtype=torch.float64, device=device)


def build_spd(cfg: Dict[str, Any], fallback_center_m: float, num_samples: int, rng: Optional[torch.Generator] = None, device=None) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    mode = str(cfg.get("mode", "narrowband")).lower()
    if mode in ("monochrome", "mono"):
        center_m = float(cfg.get("monochrome", {}).get("wavelength_m", fallback_center_m))
        wl = torch.tensor([center_m], dtype=torch.float64, device=device)
        w = torch.tensor([1.0], dtype=torch.float64, device=device)
        meta = {"mode": "monochrome", "spectrum_id": "monochrome", "center_m": float(center_m), "grid": {"wl_min_m": float(center_m), "wl_max_m": float(center_m), "num_samples": 1}, "sha256": None, "source": "analytic"}
        return wl, w, meta
    if mode in ("narrowband",):
        center_m = float(fallback_center_m)
        wl = torch.tensor([center_m], dtype=torch.float64, device=device)
        w = torch.tensor([1.0], dtype=torch.float64, device=device)
        meta = {"mode": "narrowband", "spectrum_id": "narrowband", "center_m": float(center_m), "grid": {"wl_min_m": float(center_m), "wl_max_m": float(center_m), "num_samples": 1}, "sha256": None, "source": "analytic"}
        return wl, w, meta
    if mode in ("white", "white_spectrum", "broadband"):
        white = cfg.get("white", {}) or {}
        center = float(white.get("center_wavelength_m", fallback_center_m))
        fwhm = float(white.get("fwhm_m", 3.0e-8))
        sigma = _fwhm_to_sigma(fwhm)
        wl = spectral_grid_uniform(center - 3.0 * sigma, center + 3.0 * sigma, num=num_samples, device=device)
        weights = _gaussian(wl, mu=center, sigma=sigma)
        weights = torch.clamp(weights, min=0.0)
        weights = weights / (float(torch.sum(weights).item()) + 1e-12)
        meta = {"mode": "white", "spectrum_id": "gaussian_white", "center_m": float(center), "fwhm_m": float(fwhm), "grid": {"wl_min_m": float(wl.min().item()), "wl_max_m": float(wl.max().item()), "num_samples": int(wl.numel())}, "sha256": None, "source": "analytic"}
        return wl, weights.to(torch.float64), meta
    if mode in ("spd", "template"):
        spd = cfg.get("spd", {}) or {}
        grid = spd.get("grid", {}) or {}
        wl_min_m = float(grid.get("wl_min_m", 4.0e-7))
        wl_max_m = float(grid.get("wl_max_m", 7.0e-7))
        wl = spectral_grid_uniform(wl_min_m, wl_max_m, num=num_samples, device=device)
        if "csv_path" in spd and spd["csv_path"]:
            data = np.loadtxt(spd["csv_path"], delimiter=",", dtype=np.float64)
            wl_nm = data[:, 0]
            pw = data[:, 1]
            m = np.isfinite(wl_nm) & np.isfinite(pw)
            wl_nm = wl_nm[m]
            pw = np.maximum(pw[m], 0.0)
            idx = np.argsort(wl_nm)
            wl_nm = wl_nm[idx]
            pw = pw[idx]
            wl_m = wl_nm * 1e-9
            p = np.interp(wl.cpu().numpy(), wl_m, pw, left=0.0, right=0.0)
            p = np.maximum(p, 0.0)
            weights = torch.from_numpy(p).to(torch.float64).to(device)
            weights = weights / (float(torch.sum(weights).item()) + 1e-12)
            meta = {"mode": "spd", "spectrum_id": spd.get("id", "csv"), "sha256": None, "source": "csv", "grid": {"wl_min_m": float(wl_min_m), "wl_max_m": float(wl_max_m), "num_samples": int(wl.numel())}, "csv_path": str(spd["csv_path"])}
            return wl, weights, meta
        else:
            sid = str(spd.get("id", "led_white_5000k_like"))
            # builtin templates replicated with torch
            wl_nm = wl * 1e9
            if sid == "sodium_589nm_line":
                p = _gaussian(wl_nm, mu=589.3, sigma=_fwhm_to_sigma(0.6))
            elif sid == "narrowband_filter_550nm_20nm":
                p = _gaussian(wl_nm, mu=550.0, sigma=_fwhm_to_sigma(20.0))
            elif sid == "led_white_5000k_like":
                p1 = 0.9 * _gaussian(wl_nm, mu=455.0, sigma=_fwhm_to_sigma(18.0))
                p2 = 1.0 * _gaussian(wl_nm, mu=560.0, sigma=_fwhm_to_sigma(120.0))
                p = p1 + p2
            elif sid == "halogen_warm_like":
                p = _gaussian(wl_nm, mu=610.0, sigma=_fwhm_to_sigma(180.0))
                p = p * torch.pow(wl_nm / 400.0, 1.4)
            else:
                p = _gaussian(wl_nm, mu=550.0, sigma=_fwhm_to_sigma(20.0))
            p = torch.clamp(p, min=0.0)
            weights = p / (float(torch.sum(p).item()) + 1e-12)
            meta = {"mode": "spd", "spectrum_id": sid, "sha256": None, "source": "builtin", "grid": {"wl_min_m": float(wl.min().item()), "wl_max_m": float(wl.max().item()), "num_samples": int(wl.numel())}}
            return wl, weights.to(torch.float64), meta
    if mode in ("family", "semantic", "families"):
        fam = cfg.get("family", {}) or {}
        grid = fam.get("grid", {}) or {}
        wl_min_m = float(grid.get("wl_min_m", 4.0e-7))
        wl_max_m = float(grid.get("wl_max_m", 7.0e-7))
        wl = spectral_grid_uniform(wl_min_m, wl_max_m, num=num_samples, device=device)
        center_nm = float(fam.get("sampled", {}).get("center_nm", 550.0))
        fwhm_nm = float(fam.get("sampled", {}).get("fwhm_nm", 20.0))
        shape = str(fam.get("shape", "gaussian")).lower()
        num_peaks = int(fam.get("sampled", {}).get("num_peaks", 1))
        peaks_nm = fam.get("sampled", {}).get("peaks_nm", None)
        peaks_amp = fam.get("sampled", {}).get("peaks_amp", None)
        wl_nm = wl * 1e9
        if shape in ("gaussian",):
            p = _gaussian(wl_nm, mu=center_nm, sigma=_fwhm_to_sigma(fwhm_nm))
        elif shape in ("lorentzian", "cauchy"):
            gamma = float(fwhm_nm) / 2.0
            p = 1.0 / (1.0 + ((wl_nm - center_nm) / gamma) ** 2)
        elif shape in ("multipeak", "multi_peak", "mixture"):
            sigma = _fwhm_to_sigma(fwhm_nm)
            p = torch.zeros_like(wl_nm, dtype=torch.float64)
            plist = peaks_nm if isinstance(peaks_nm, list) else [float(center_nm)]
            amp = peaks_amp if isinstance(peaks_amp, list) and len(peaks_amp) == len(plist) else [1.0 / max(len(plist), 1)] * len(plist)
            for mu, a in zip(plist, amp):
                p = p + float(a) * _gaussian(wl_nm, mu=float(mu), sigma=sigma)
        else:
            p = _gaussian(wl_nm, mu=center_nm, sigma=_fwhm_to_sigma(fwhm_nm))
            shape = "gaussian"
            num_peaks = 1
        p = torch.clamp(p, min=0.0)
        weights = p / (float(torch.sum(p).item()) + 1e-12)
        meta = {"mode": "family", "family_id": fam.get("id", "led_narrowband"), "shape": shape, "center_nm": center_nm, "center_m": float(center_nm) * 1e-9, "fwhm_nm": fwhm_nm, "fwhm_m": float(fwhm_nm) * 1e-9, "num_peaks": int(num_peaks), "peaks_nm": peaks_nm, "peaks_amp": peaks_amp, "source": "sampled", "grid": {"wl_min_m": float(wl.min().item()), "wl_max_m": float(wl.max().item()), "num_samples": int(wl.numel())}}
        return wl, weights.to(torch.float64), meta
    raise ValueError(f"Unsupported light.mode={mode}")
