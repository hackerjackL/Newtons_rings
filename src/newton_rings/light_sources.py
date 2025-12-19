"""
Light source spectral power distributions (SPD) and spectral sampling helpers.

Design goals (benchmark-grade):
- Reproducible: each spectrum has a stable id and (optional) file hash.
- Extensible: built-in templates + CSV import.
- Physics-aligned: we expose a complex spectral integral interface that can
  be used to model partial coherence effects (fringe contrast decay).

All wavelengths are in meters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from newton_rings.utils_hash import sha256_file


@dataclass(frozen=True)
class SPD:
    """Discrete SPD sampled on a wavelength grid."""

    spd_id: str
    wavelengths_m: np.ndarray  # (N,)
    power: np.ndarray          # (N,), non-negative (arbitrary units)
    source: str                # 'builtin' | 'csv'
    sha256: Optional[str] = None

    def normalized_weights(self) -> np.ndarray:
        p = np.maximum(self.power.astype(np.float64), 0.0)
        s = float(np.sum(p))
        if s <= 0:
            return np.ones_like(p, dtype=np.float64) / max(int(p.size), 1)
        return (p / s).astype(np.float64)


def _gaussian(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    sigma = float(max(sigma, 1e-12))
    return np.exp(-0.5 * ((x - float(mu)) / sigma) ** 2)


def _fwhm_to_sigma(fwhm: float) -> float:
    return float(fwhm) / (2.0 * np.sqrt(2.0 * np.log(2.0)) + 1e-12)


def builtin_spd_ids() -> Tuple[str, ...]:
    """
    Built-in SPD templates.

    Notes:
        These templates are not claiming to be exact measured SPDs. They are
        smooth, distinct, and designed to yield meaningful domain shifts.
        For paper-grade realism, you can replace them with measured CSV SPDs.
    """
    return (
        "sodium_589nm_line",
        "narrowband_filter_550nm_20nm",
        "led_white_5000k_like",
        "halogen_warm_like",
    )


def get_builtin_spd(spd_id: str, wavelengths_m: np.ndarray) -> SPD:
    wl = wavelengths_m.astype(np.float64)
    wl_nm = wl * 1e9
    sid = str(spd_id)

    if sid == "sodium_589nm_line":
        # Approximate a spectral line with very small width (0.6 nm FWHM).
        mu = 589.3
        sigma = _fwhm_to_sigma(0.6)
        p = _gaussian(wl_nm, mu=mu, sigma=sigma)
    elif sid == "narrowband_filter_550nm_20nm":
        mu = 550.0
        sigma = _fwhm_to_sigma(20.0)
        p = _gaussian(wl_nm, mu=mu, sigma=sigma)
    elif sid == "led_white_5000k_like":
        # A simple two-peak LED-like spectrum (blue pump + broad phosphor).
        p1 = 0.9 * _gaussian(wl_nm, mu=455.0, sigma=_fwhm_to_sigma(18.0))
        p2 = 1.0 * _gaussian(wl_nm, mu=560.0, sigma=_fwhm_to_sigma(120.0))
        p = p1 + p2
    elif sid == "halogen_warm_like":
        # Smooth warm spectrum (broad, red-heavy).
        # Use a wide Gaussian centered in the orange-red.
        p = _gaussian(wl_nm, mu=610.0, sigma=_fwhm_to_sigma(180.0))
        p *= (wl_nm / 400.0) ** 1.4
    else:
        raise ValueError(f"Unknown builtin spd_id={sid}. Available: {builtin_spd_ids()}")

    p = np.maximum(p, 0.0).astype(np.float64)
    return SPD(spd_id=sid, wavelengths_m=wl, power=p, source="builtin", sha256=None)


def load_spd_csv(path: Path, spd_id: Optional[str] = None) -> SPD:
    """
    Load SPD from CSV.

    Expected CSV format:
        wavelength_nm,power

    Notes:
        - We sort by wavelength and drop non-finite rows.
        - Units: wavelength in nm, power arbitrary non-negative.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    data = np.loadtxt(p, delimiter=",", dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("SPD CSV must have at least 2 columns: wavelength_nm,power")
    wl_nm = data[:, 0]
    pw = data[:, 1]
    m = np.isfinite(wl_nm) & np.isfinite(pw)
    wl_nm = wl_nm[m]
    pw = pw[m]
    idx = np.argsort(wl_nm)
    wl_nm = wl_nm[idx]
    pw = np.maximum(pw[idx], 0.0)

    wl_m = wl_nm * 1e-9
    sid = spd_id if spd_id else f"csv:{p.stem}"
    return SPD(
        spd_id=str(sid),
        wavelengths_m=wl_m.astype(np.float64),
        power=pw.astype(np.float64),
        source="csv",
        sha256=sha256_file(p),
    )


def spectral_grid_uniform(wl_min_m: float, wl_max_m: float, num: int) -> np.ndarray:
    num = int(max(3, num))
    return np.linspace(float(wl_min_m), float(wl_max_m), num=num, dtype=np.float64)


def build_spd(
    cfg: Dict,
    fallback_center_m: float,
    num_samples: int,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Build wavelength samples and normalized source weights from light config.

    Supported modes:
    - monochrome: single wavelength
    - narrowband: single wavelength (provided by params)
    - white: Gaussian spectrum in [center ± 3σ]
    - spd: template SPD (builtin) or CSV

    Returns:
        wavelengths_m: (N,)
        weights: (N,), sum to 1
        meta: dict to be recorded in labels (spectrum_id/hash/params)
    """
    mode = str(cfg.get("mode", "narrowband")).lower()

    if mode in ("monochrome", "mono"):
        wl = np.array([float(cfg.get("monochrome", {}).get("wavelength_m", fallback_center_m))], dtype=np.float64)
        w = np.array([1.0], dtype=np.float64)
        meta = {"mode": "monochrome", "spectrum_id": "monochrome", "sha256": None}
        return wl, w, meta

    if mode in ("narrowband",):
        wl = np.array([float(fallback_center_m)], dtype=np.float64)
        w = np.array([1.0], dtype=np.float64)
        meta = {"mode": "narrowband", "spectrum_id": "narrowband", "sha256": None}
        return wl, w, meta

    if mode in ("white", "white_spectrum", "broadband"):
        white = cfg.get("white", {}) or {}
        center = float(white.get("center_wavelength_m", fallback_center_m))
        fwhm = float(white.get("fwhm_m", 3.0e-8))
        sigma = _fwhm_to_sigma(fwhm)
        wl = spectral_grid_uniform(center - 3.0 * sigma, center + 3.0 * sigma, num=num_samples)
        weights = _gaussian(wl, mu=center, sigma=sigma)
        weights = np.maximum(weights, 0.0)
        weights = weights / (float(np.sum(weights)) + 1e-12)
        meta = {"mode": "white", "spectrum_id": "gaussian_white", "center_m": center, "fwhm_m": fwhm, "sha256": None}
        return wl, weights.astype(np.float64), meta

    if mode in ("spd", "template"):
        spd = cfg.get("spd", {}) or {}
        grid = spd.get("grid", {}) or {}
        wl_min_m = float(grid.get("wl_min_m", 4.0e-7))
        wl_max_m = float(grid.get("wl_max_m", 7.0e-7))
        wl = spectral_grid_uniform(wl_min_m, wl_max_m, num=num_samples)

        if "csv_path" in spd and spd["csv_path"]:
            spd_obj = load_spd_csv(Path(spd["csv_path"]), spd_id=spd.get("id", None))
            # Interpolate CSV SPD to our uniform grid
            p = np.interp(wl, spd_obj.wavelengths_m, spd_obj.power, left=0.0, right=0.0)
            meta = {"mode": "spd", "spectrum_id": spd_obj.spd_id, "sha256": spd_obj.sha256, "source": "csv"}
        else:
            sid = str(spd.get("id", "led_white_5000k_like"))
            spd_obj = get_builtin_spd(sid, wavelengths_m=wl)
            p = spd_obj.power
            meta = {"mode": "spd", "spectrum_id": spd_obj.spd_id, "sha256": None, "source": "builtin"}

        p = np.maximum(p, 0.0)
        w = p / (float(np.sum(p)) + 1e-12)
        return wl, w.astype(np.float64), meta

    raise ValueError(f"Unsupported light.mode={mode}")


