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
from typing import Dict, Optional, Tuple, Any

import numpy as np

from newton_rings_torch.utils_hash import sha256_file, sha256_bytes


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


def _json_sha256(obj: Dict[str, Any]) -> str:
    """
    Stable content hash for sampled spectra.
    We sort keys to guarantee stability across runs/platforms.
    """
    import json
    b = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(b)


def _as_range_nm(x: Any, default_min_nm: float, default_max_nm: float) -> Tuple[float, float]:
    """
    Parse a {min_nm,max_nm} dict or 2-list to (min_nm,max_nm).
    """
    if isinstance(x, dict):
        lo = float(x.get("min_nm", default_min_nm))
        hi = float(x.get("max_nm", default_max_nm))
    elif isinstance(x, (list, tuple)) and len(x) >= 2:
        lo, hi = float(x[0]), float(x[1])
    else:
        lo, hi = float(default_min_nm), float(default_max_nm)
    if hi < lo:
        lo, hi = hi, lo
    return lo, hi


def _sample_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(float(lo), float(hi)))


def _sample_loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    lo = float(max(lo, 1e-12))
    hi = float(max(hi, lo * 1.000001))
    u = float(rng.uniform(0.0, 1.0))
    return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))


def _lorentzian(x: np.ndarray, mu: float, gamma: float) -> np.ndarray:
    """
    Simple Lorentzian peak.
    gamma: HWHM (half-width at half-maximum).
    """
    g = float(max(gamma, 1e-12))
    return 1.0 / (1.0 + ((x - float(mu)) / g) ** 2)


def _build_family_spectrum(
    family_cfg: Dict[str, Any],
    wl_m: np.ndarray,
    rng: Optional[np.random.Generator],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Build a semantic "light family" spectrum (paper-grade, diagnosable).

    The key design is **hierarchical**:
    - family_id (semantic type): LED narrowband / LED white / halogen / sodium line / etc.
    - hyper-priors sample center/bandwidth/shape parameters continuously.
    - OOD can shift type / bandwidth / shape separately.

    If `family_cfg` already contains a `sampled` block, we use it deterministically.
    Otherwise, we require rng to sample.
    """
    wl_nm = wl_m.astype(np.float64) * 1e9

    # Allow lists to define a semantic mixture inside one split (sampled per-image).
    fam_id_raw = family_cfg.get("id", "led_narrowband")
    shape_raw = family_cfg.get("shape", "gaussian")

    id_candidates = None
    if isinstance(fam_id_raw, (list, tuple)) and len(fam_id_raw) > 0:
        id_candidates = [str(x).strip() for x in fam_id_raw]
        if rng is None:
            fam_id = str(id_candidates[0])
        else:
            fam_id = str(rng.choice(np.array(id_candidates, dtype=object)))
    else:
        fam_id = str(fam_id_raw).strip()

    shape_candidates = None
    if isinstance(shape_raw, (list, tuple)) and len(shape_raw) > 0:
        shape_candidates = [str(x).lower().strip() for x in shape_raw]
        if rng is None:
            shape = str(shape_candidates[0])
        else:
            shape = str(rng.choice(np.array(shape_candidates, dtype=object)))
    else:
        shape = str(shape_raw).lower().strip()
    sampled = family_cfg.get("sampled", None)

    if isinstance(sampled, dict) and sampled:
        center_nm = float(sampled.get("center_nm"))
        fwhm_nm = float(sampled.get("fwhm_nm", 20.0))
        num_peaks = int(sampled.get("num_peaks", 1))
        peaks_nm = sampled.get("peaks_nm", None)
        peaks_amp = sampled.get("peaks_amp", None)
    else:
        if rng is None:
            raise ValueError("light.mode=family requires rng when no family.sampled is provided.")

        # Default hyper-priors (can be overridden per config / per split)
        center_lo, center_hi = _as_range_nm(family_cfg.get("center_nm", None), 450.0, 650.0)
        # Bandwidth (FWHM) in nm; use log-uniform to cover narrow->broad smoothly
        fwhm_lo, fwhm_hi = _as_range_nm(family_cfg.get("fwhm_nm", None), 5.0, 180.0)
        fwhm_dist = str(family_cfg.get("fwhm_dist", "loguniform")).lower()

        # Number of peaks (for shape OOD): 1 for Gaussian/lorentzian; allow >1 for multi-peak LED-like
        npeaks_cfg = family_cfg.get("num_peaks", None)
        if isinstance(npeaks_cfg, dict):
            pmin = int(npeaks_cfg.get("min", 1))
            pmax = int(npeaks_cfg.get("max", 1))
        elif isinstance(npeaks_cfg, int):
            pmin = pmax = int(npeaks_cfg)
        else:
            pmin, pmax = (1, 1)
        pmin = max(1, pmin)
        pmax = max(pmin, pmax)

        center_nm = _sample_uniform(rng, center_lo, center_hi)
        if fwhm_dist in ("uniform",):
            fwhm_nm = _sample_uniform(rng, fwhm_lo, fwhm_hi)
        else:
            fwhm_nm = _sample_loguniform(rng, fwhm_lo, fwhm_hi)

        num_peaks = int(rng.integers(pmin, pmax + 1))
        peaks_nm = None
        peaks_amp = None
        if shape in ("multipeak", "multi_peak", "mixture"):
            # Sample multiple peaks around a base center with mild jitter
            jitter_nm = float(family_cfg.get("peak_jitter_nm", 25.0))
            peaks_nm = [float(center_nm + rng.normal(0.0, jitter_nm)) for _ in range(num_peaks)]
            # Random positive amplitudes normalized later
            a = rng.uniform(0.5, 1.5, size=(num_peaks,))
            peaks_amp = [float(x) for x in (a / (float(np.sum(a)) + 1e-12)).tolist()]
        else:
            num_peaks = 1

    # Family semantics: you can enforce physical-ish defaults per family_id
    if fam_id in ("sodium", "sodium_589", "sodium_line", "sodium_589nm_line"):
        # Anchor domain: near 589.3 nm line, extremely narrow
        center_nm = 589.3
        fwhm_nm = float(min(fwhm_nm, 1.0))
        shape = "gaussian"
        num_peaks = 1

    if fam_id in ("halogen", "halogen_warm"):
        # Halogen: warm broadband source
        # Note: We no longer force minimum FWHM to allow coherence-aware simulation.
        # The coherence decay model in spectral.py handles visibility reduction
        # for wide bandwidths naturally via Wiener-Khinchin theorem.
        # Users can configure narrower halogen-like sources if needed for testing.
        shape = "gaussian"
        num_peaks = 1
        # Apply mild warm skew but preserve user-specified bandwidth
        # fwhm_nm is preserved from config to allow controlled OOD testing

    if fam_id in ("led_white", "white_led", "led_phosphor"):
        # Common white LED: multi-peak encouraged
        if shape not in ("multipeak", "mixture", "multi_peak"):
            shape = "multipeak"
        num_peaks = int(max(num_peaks, 2))
        if peaks_nm is None:
            # Blue pump + broad phosphor-ish bump
            peaks_nm = [455.0, float(center_nm)]
            peaks_amp = [0.45, 0.55]

    # Build power curve on grid
    if shape in ("gaussian",):
        sigma = _fwhm_to_sigma(float(fwhm_nm))
        p = _gaussian(wl_nm, mu=float(center_nm), sigma=sigma)
    elif shape in ("lorentzian", "cauchy"):
        gamma = float(fwhm_nm) / 2.0
        p = _lorentzian(wl_nm, mu=float(center_nm), gamma=gamma)
    elif shape in ("multipeak", "multi_peak", "mixture"):
        # Mixture of Gaussians with shared bandwidth by default
        sigma = _fwhm_to_sigma(float(fwhm_nm))
        p = np.zeros_like(wl_nm, dtype=np.float64)
        peaks_nm = peaks_nm if isinstance(peaks_nm, list) else [float(center_nm)]
        if peaks_amp is None or not isinstance(peaks_amp, list) or len(peaks_amp) != len(peaks_nm):
            peaks_amp = [1.0 / max(len(peaks_nm), 1)] * len(peaks_nm)
        for mu, a in zip(peaks_nm, peaks_amp):
            p += float(a) * _gaussian(wl_nm, mu=float(mu), sigma=sigma)
    else:
        # Unknown -> gaussian fallback
        sigma = _fwhm_to_sigma(float(fwhm_nm))
        p = _gaussian(wl_nm, mu=float(center_nm), sigma=sigma)
        shape = "gaussian"
        num_peaks = 1

    p = np.maximum(p, 0.0).astype(np.float64)

    meta = {
        "mode": "family",
        "family_id": fam_id,
        "shape": shape,
        "center_nm": float(center_nm),
        "center_m": float(center_nm) * 1e-9,
        "fwhm_nm": float(fwhm_nm),
        "fwhm_m": float(fwhm_nm) * 1e-9,
        "num_peaks": int(num_peaks),
        "peaks_nm": peaks_nm,
        "peaks_amp": peaks_amp,
        "source": "sampled",
        "grid": {
            "wl_min_m": float(np.min(wl_m)) if wl_m.size else None,
            "wl_max_m": float(np.max(wl_m)) if wl_m.size else None,
            "num_samples": int(wl_m.size),
        },
    }
    if id_candidates is not None:
        meta["family_id_candidates"] = id_candidates
    if shape_candidates is not None:
        meta["shape_candidates"] = shape_candidates
    # A stable identifier suitable for stratified reporting
    meta["spectrum_id"] = f"family:{fam_id}|shape:{shape}"
    # Content hash to make the sample fully traceable
    meta["sha256"] = _json_sha256(meta)
    return p, meta


def build_spd(
    cfg: Dict,
    fallback_center_m: float,
    num_samples: int,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Build wavelength samples and normalized source weights from light config.

    Supported modes:
    - monochrome: single wavelength
    - narrowband: single wavelength (provided by params)
    - white: Gaussian spectrum in [center ± 3σ]
    - spd: template SPD (builtin) or CSV
    - family: semantic light family with hyper-prior sampling (diagnosable OOD)

    Returns:
        wavelengths_m: (N,)
        weights: (N,), sum to 1
        meta: dict to be recorded in labels (spectrum_id/hash/params)
    """
    mode = str(cfg.get("mode", "narrowband")).lower()

    if mode in ("monochrome", "mono"):
        center_m = float(cfg.get("monochrome", {}).get("wavelength_m", fallback_center_m))
        wl = np.array([center_m], dtype=np.float64)
        w = np.array([1.0], dtype=np.float64)
        meta = {
            "mode": "monochrome",
            "spectrum_id": "monochrome",
            "center_m": float(center_m),
            "grid": {"wl_min_m": float(center_m), "wl_max_m": float(center_m), "num_samples": 1},
            "sha256": None,
            "source": "analytic",
        }
        return wl, w, meta

    if mode in ("narrowband",):
        center_m = float(fallback_center_m)
        wl = np.array([center_m], dtype=np.float64)
        w = np.array([1.0], dtype=np.float64)
        meta = {
            "mode": "narrowband",
            "spectrum_id": "narrowband",
            "center_m": float(center_m),
            "grid": {"wl_min_m": float(center_m), "wl_max_m": float(center_m), "num_samples": 1},
            "sha256": None,
            "source": "analytic",
        }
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
        meta = {
            "mode": "white",
            "spectrum_id": "gaussian_white",
            "center_m": float(center),
            "fwhm_m": float(fwhm),
            "grid": {"wl_min_m": float(np.min(wl)), "wl_max_m": float(np.max(wl)), "num_samples": int(wl.size)},
            "sha256": None,
            "source": "analytic",
        }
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
            meta = {
                "mode": "spd",
                "spectrum_id": spd_obj.spd_id,
                "sha256": spd_obj.sha256,
                "source": "csv",
                "grid": {"wl_min_m": float(np.min(wl)), "wl_max_m": float(np.max(wl)), "num_samples": int(wl.size)},
                "csv_path": str(spd["csv_path"]),
            }
        else:
            sid = str(spd.get("id", "led_white_5000k_like"))
            spd_obj = get_builtin_spd(sid, wavelengths_m=wl)
            p = spd_obj.power
            meta = {
                "mode": "spd",
                "spectrum_id": spd_obj.spd_id,
                "sha256": None,
                "source": "builtin",
                "grid": {"wl_min_m": float(np.min(wl)), "wl_max_m": float(np.max(wl)), "num_samples": int(wl.size)},
            }

        p = np.maximum(p, 0.0)
        w = p / (float(np.sum(p)) + 1e-12)
        # Record effective center wavelength for downstream physics tasks (reference λ).
        meta["center_m"] = float(np.sum(wl * w))
        return wl, w.astype(np.float64), meta

    if mode in ("family", "semantic", "families"):
        fam = cfg.get("family", {}) or {}
        grid = fam.get("grid", {}) or {}
        wl_min_m = float(grid.get("wl_min_m", 4.0e-7))
        wl_max_m = float(grid.get("wl_max_m", 7.0e-7))
        wl = spectral_grid_uniform(wl_min_m, wl_max_m, num=num_samples)
        p, meta = _build_family_spectrum(family_cfg=fam, wl_m=wl, rng=rng)
        w = p / (float(np.sum(p)) + 1e-12)
        return wl, w.astype(np.float64), meta

    raise ValueError(f"Unsupported light.mode={mode}")


def rebuild_spd_from_meta(meta: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rebuild (wavelengths_m, weights) from a recorded meta dict.
    This is crucial for paper-grade traceability and for computing coherence-aware
    diagnostics without storing full SPD arrays in labels.
    """
    mode = str((meta or {}).get("mode", "unknown")).lower()
    grid = (meta or {}).get("grid", {}) or {}
    wl_min_m = float(grid.get("wl_min_m", 4.0e-7))
    wl_max_m = float(grid.get("wl_max_m", 7.0e-7))
    num = int(grid.get("num_samples", 21))

    if mode in ("monochrome", "narrowband"):
        c = float(meta.get("center_m", 5.5e-7))
        wl = np.array([c], dtype=np.float64)
        w = np.array([1.0], dtype=np.float64)
        return wl, w

    if mode in ("white",):
        center = float(meta.get("center_m", 5.5e-7))
        fwhm = float(meta.get("fwhm_m", 3.0e-8))
        sigma = _fwhm_to_sigma(fwhm)
        wl = spectral_grid_uniform(center - 3.0 * sigma, center + 3.0 * sigma, num=num)
        weights = _gaussian(wl, mu=center, sigma=sigma)
        weights = np.maximum(weights, 0.0)
        weights = weights / (float(np.sum(weights)) + 1e-12)
        return wl, weights.astype(np.float64)

    if mode in ("spd",):
        # Prefer builtin reconstruction; CSV requires the path to exist.
        src = str(meta.get("source", "builtin")).lower()
        wl = spectral_grid_uniform(wl_min_m, wl_max_m, num=num)
        sid = str(meta.get("spectrum_id", "led_white_5000k_like"))
        if src == "csv":
            pth = meta.get("csv_path", None)
            if pth:
                spd_obj = load_spd_csv(Path(pth), spd_id=sid)
                p = np.interp(wl, spd_obj.wavelengths_m, spd_obj.power, left=0.0, right=0.0)
                p = np.maximum(p, 0.0)
                w = p / (float(np.sum(p)) + 1e-12)
                return wl, w.astype(np.float64)
            # If CSV path is unavailable, fall back to uniform (diagnostic-only).
            return wl, (np.ones_like(wl, dtype=np.float64) / float(max(wl.size, 1)))
        # builtin
        spd_obj = get_builtin_spd(sid, wavelengths_m=wl)
        p = np.maximum(spd_obj.power.astype(np.float64), 0.0)
        w = p / (float(np.sum(p)) + 1e-12)
        return wl, w.astype(np.float64)

    if mode in ("family",):
        wl = spectral_grid_uniform(wl_min_m, wl_max_m, num=num)
        fam_cfg = {
            "id": meta.get("family_id", "led_narrowband"),
            "shape": meta.get("shape", "gaussian"),
            "sampled": {
                "center_nm": float(meta.get("center_nm", float(meta.get("center_m", 5.5e-7) * 1e9))),
                "fwhm_nm": float(meta.get("fwhm_nm", float(meta.get("fwhm_m", 2.0e-8) * 1e9))),
                "num_peaks": int(meta.get("num_peaks", 1)),
                "peaks_nm": meta.get("peaks_nm", None),
                "peaks_amp": meta.get("peaks_amp", None),
            },
        }
        p, _m = _build_family_spectrum(family_cfg=fam_cfg, wl_m=wl, rng=None)
        p = np.maximum(p, 0.0)
        w = p / (float(np.sum(p)) + 1e-12)
        return wl, w.astype(np.float64)

    # Unknown: return a safe uniform spectrum on a reasonable grid.
    wl = spectral_grid_uniform(wl_min_m, wl_max_m, num=num)
    return wl, (np.ones_like(wl, dtype=np.float64) / float(max(wl.size, 1)))


