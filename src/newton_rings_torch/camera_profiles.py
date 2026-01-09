"""
Camera spectral response profiles (RGB) and camera families.

Benchmark-grade requirements:
- Provide a small set of **named camera families** (Cam-A/Cam-B/Cam-C) that
  create semantically meaningful OOD-Cam shifts.
- Support CSV import of measured QE curves (future sim-to-real alignment).
- Record stable identifiers (profile id + optional SHA256) in labels.

All functions operate on wavelengths in meters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from newton_rings_torch.utils_hash import sha256_file


def _gaussian(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    sigma = float(max(sigma, 1e-12))
    return np.exp(-0.5 * ((x - float(mu)) / sigma) ** 2)


def _normalize01(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float64, copy=False)
    m = float(np.max(v)) if v.size else 0.0
    if m <= 0:
        return np.zeros_like(v, dtype=np.float64)
    return (v / m).astype(np.float64)


def available_camera_profiles() -> Dict[str, Dict[str, float]]:
    """
    Return available RGB response profiles.

    Notes:
        Values are defined in nanometers for readability and converted internally.
    """
    # Peak (nm) and sigma (nm) per channel, roughly mimicking typical Bayer RGB QE.
    return {
        # Default, reasonably balanced "generic" camera.
        "generic_rgb_v1": {
            "r_mu_nm": 610.0,
            "r_sigma_nm": 55.0,
            "g_mu_nm": 540.0,
            "g_sigma_nm": 45.0,
            "b_mu_nm": 460.0,
            "b_sigma_nm": 40.0,
            # Relative peak amplitudes (rough, for color realism)
            "r_amp": 0.75,
            "g_amp": 1.00,
            "b_amp": 0.55,
        },
        # Warmer response: red shifted longer, blue slightly weaker.
        "cam_warm_v1": {
            "r_mu_nm": 625.0,
            "r_sigma_nm": 60.0,
            "g_mu_nm": 545.0,
            "g_sigma_nm": 45.0,
            "b_mu_nm": 455.0,
            "b_sigma_nm": 38.0,
            "r_amp": 0.85,
            "g_amp": 1.00,
            "b_amp": 0.45,
        },
        # Cooler response: blue/green emphasized, red shifted shorter.
        "cam_cool_v1": {
            "r_mu_nm": 600.0,
            "r_sigma_nm": 52.0,
            "g_mu_nm": 535.0,
            "g_sigma_nm": 48.0,
            "b_mu_nm": 470.0,
            "b_sigma_nm": 42.0,
            "r_amp": 0.65,
            "g_amp": 0.95,
            "b_amp": 0.70,
        },
        # Named camera families (benchmark semantics)
        # Cam-A: balanced
        "camA_family_v1": {
            "r_mu_nm": 610.0,
            "r_sigma_nm": 58.0,
            "g_mu_nm": 540.0,
            "g_sigma_nm": 48.0,
            "b_mu_nm": 460.0,
            "b_sigma_nm": 42.0,
            "r_amp": 0.75,
            "g_amp": 1.00,
            "b_amp": 0.55,
        },
        # Cam-B: green-heavy (narrower G)
        "camB_family_v1": {
            "r_mu_nm": 605.0,
            "r_sigma_nm": 50.0,
            "g_mu_nm": 535.0,
            "g_sigma_nm": 38.0,
            "b_mu_nm": 455.0,
            "b_sigma_nm": 45.0,
            "r_amp": 0.70,
            "g_amp": 1.10,
            "b_amp": 0.55,
        },
        # Cam-C: red-heavy (R shifted longer)
        "camC_family_v1": {
            "r_mu_nm": 630.0,
            "r_sigma_nm": 55.0,
            "g_mu_nm": 545.0,
            "g_sigma_nm": 52.0,
            "b_mu_nm": 450.0,
            "b_sigma_nm": 36.0,
            "r_amp": 0.95,
            "g_amp": 1.00,
            "b_amp": 0.40,
        },
    }


def _calibrate_response(resp: np.ndarray, mode: str) -> np.ndarray:
    """
    Calibrate spectral response scaling semantics.

    Args:
        resp: (3,N) non-negative array
        mode:
          - 'absolute': preserve channel amplitude ratios (global normalize only if needed)
          - 'relative_shape': preserve shapes, keep cross-channel amplitude ratios (global normalize)
          - 'per_channel_norm': normalize each channel independently (legacy, may desaturate colors)
    """
    mode = str(mode or "absolute").lower()
    x = np.maximum(resp.astype(np.float64, copy=False), 0.0)
    if mode in ("per_channel", "per_channel_norm", "channel_norm", "legacy"):
        out = np.stack([_normalize01(x[0]), _normalize01(x[1]), _normalize01(x[2])], axis=0)
        return out.astype(np.float64)

    # absolute / relative_shape: normalize globally to keep values in [0,1] without changing channel ratios
    m = float(np.max(x)) if x.size else 0.0
    if m <= 0:
        return np.zeros_like(x, dtype=np.float64)
    return (x / m).astype(np.float64)


def get_camera_rgb_response(profile: str, wavelengths_m: np.ndarray, calibration_mode: str = "absolute") -> np.ndarray:
    """
    Get RGB spectral sensitivity curves for a given profile.

    Args:
        profile: Profile id. See available_camera_profiles().
        wavelengths_m: Shape (N,) wavelengths in meters.

    Returns:
        resp: Shape (3, N) array in [0, 1] (R, G, B).
    """
    profiles = available_camera_profiles()
    prof = profiles.get(str(profile), profiles["generic_rgb_v1"])

    wl_nm = wavelengths_m.astype(np.float64) * 1e9

    r = float(prof.get("r_amp", 1.0)) * _gaussian(wl_nm, prof["r_mu_nm"], prof["r_sigma_nm"])
    g = float(prof.get("g_amp", 1.0)) * _gaussian(wl_nm, prof["g_mu_nm"], prof["g_sigma_nm"])
    b = float(prof.get("b_amp", 1.0)) * _gaussian(wl_nm, prof["b_mu_nm"], prof["b_sigma_nm"])

    resp = np.stack([r, g, b], axis=0).astype(np.float64)
    resp = _calibrate_response(resp, mode=calibration_mode)
    return resp


@dataclass(frozen=True)
class CameraResponse:
    """Discrete RGB spectral sensitivity curves with provenance info."""

    profile_id: str
    source: str                # 'builtin' | 'csv'
    sha256: Optional[str]
    wavelengths_m: np.ndarray  # (N,)
    response_rgb: np.ndarray   # (3,N) in [0,1]


def build_camera_response(rgb_cfg: Dict, wavelengths_m: np.ndarray) -> CameraResponse:
    """
    Build a camera response from camera.rgb configuration.

    Supported:
    - builtin gaussian profiles via rgb_cfg['profile']
    - CSV QE curves via rgb_cfg['qe_csv_path'] (nm,Q_R,Q_G,Q_B)
    """
    wl = wavelengths_m.astype(np.float64)
    calib = str(rgb_cfg.get("qe_calibration_mode", "absolute"))

    # CSV import path (future sim-to-real)
    qe_path = rgb_cfg.get("qe_csv_path", None)
    if qe_path:
        p = Path(qe_path)
        if not p.exists():
            raise FileNotFoundError(str(p))
        data = np.loadtxt(p, delimiter=",", dtype=np.float64)
        if data.ndim != 2 or data.shape[1] < 4:
            raise ValueError("QE CSV must have 4 columns: wavelength_nm,Q_R,Q_G,Q_B")
        wl_nm = data[:, 0]
        Q = data[:, 1:4]
        m = np.isfinite(wl_nm) & np.all(np.isfinite(Q), axis=1)
        wl_nm = wl_nm[m]
        Q = Q[m]
        idx = np.argsort(wl_nm)
        wl_nm = wl_nm[idx]
        Q = Q[idx]
        wl_m = wl_nm * 1e-9

        # Interpolate to requested grid
        Qr = np.interp(wl, wl_m, Q[:, 0], left=0.0, right=0.0)
        Qg = np.interp(wl, wl_m, Q[:, 1], left=0.0, right=0.0)
        Qb = np.interp(wl, wl_m, Q[:, 2], left=0.0, right=0.0)
        resp = np.stack([_normalize01(Qr), _normalize01(Qg), _normalize01(Qb)], axis=0).astype(np.float64)
        # For CSV, treat values as absolute unless user explicitly requests per-channel normalization.
        resp = _calibrate_response(resp, mode=calib)

        sha = sha256_file(p)
        pid = str(rgb_cfg.get("profile_id", f"csv:{p.stem}"))
        full_id = f"{pid}|sha256:{sha}"
        return CameraResponse(profile_id=full_id, source="csv", sha256=sha, wavelengths_m=wl, response_rgb=resp)

    # Built-in profile
    prof = str(rgb_cfg.get("profile", "generic_rgb_v1"))
    resp = get_camera_rgb_response(profile=prof, wavelengths_m=wl, calibration_mode=calib)
    return CameraResponse(profile_id=prof, source="builtin", sha256=None, wavelengths_m=wl, response_rgb=resp)


