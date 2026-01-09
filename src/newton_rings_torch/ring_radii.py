"""
Ring radii computation for Newton's Rings ground truth.

Provides analytical ring radii calculations for:
- T1/T2: Basic ring radii (isotropic)
- T3: Ring sequence with axis-aware radii (astigmatic support)
- T4: Fringe detection ground truth with coherence diagnostics

Physics model:
    r_m² = (m × λ × R) / n
    where m = ring order, λ = wavelength, R = curvature radius, n = refractive index

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def compute_ring_radii_px(
    params: Dict[str, Any],
    pixel_size_m: float,
    m_max: int = 30
) -> Dict[str, Any]:
    """
    Compute analytical ring radii for ground truth labels.
    
    Uses the thin-film interference formula:
        r_m² = (m × λ × R) / n
        r_m = √(m × λ × R / n)
    
    Returns:
        Dict with model equation, m_max, and list of ring radii
    """
    # Use center wavelength for white light mode
    lam = float(params.get("white_center_wavelength_m", params["wavelength_m"]))
    R = float(params["curvature_radius_m"])
    n = float(params["refractive_index"])
    
    rings = []
    for m in range(1, m_max + 1):
        rm_m = np.sqrt((m * lam * R) / max(n, 1e-12))
        rm_px = float(rm_m / max(pixel_size_m, 1e-12))
        rings.append({"m": m, "r_px": rm_px})
    
    return {
        "model": "r² = (m × λ × R) / n",
        "m_max": int(m_max),
        "rings": rings
    }


def compute_ring_radii_px_axes(
    params: Dict[str, Any],
    pixel_size_m: float,
    m_max: int = 30,
) -> Dict[str, Any]:
    """
    Ring radii along principal axes for astigmatic (Rx != Ry) cases.

    Along x-axis (y=0): r_x² = (m × λ × Rx) / n
    Along y-axis (x=0): r_y² = (m × λ × Ry) / n
    Provide an isotropic proxy r_eq = sqrt((r_x² + r_y²)/2) for methods that
    operate on radial averages.
    """
    lam = float(params.get("white_center_wavelength_m", params["wavelength_m"]))
    n = float(params["refractive_index"])
    Rx = float(params.get("curvature_radius_x_m", params["curvature_radius_m"]))
    Ry = float(params.get("curvature_radius_y_m", params["curvature_radius_m"]))

    rings = []
    for m in range(1, int(m_max) + 1):
        rx_m = np.sqrt((m * lam * Rx) / max(n, 1e-12))
        ry_m = np.sqrt((m * lam * Ry) / max(n, 1e-12))
        rx_px = float(rx_m / max(pixel_size_m, 1e-12))
        ry_px = float(ry_m / max(pixel_size_m, 1e-12))
        r_eq_px = float(np.sqrt(0.5 * (rx_px * rx_px + ry_px * ry_px)))
        rings.append({"m": int(m), "r_x_px": rx_px, "r_y_px": ry_px, "r_eq_px": r_eq_px})

    return {
        "model": "r_x² = (m × λ × Rx)/n, r_y² = (m × λ × Ry)/n",
        "m_max": int(m_max),
        "rings": rings,
    }


def coherence_magnitude_by_order(
    sim_params: Dict[str, Any],
    ring_axes: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Approximate partial-coherence envelope per fringe order m using the *same*
    spectral integral as the simulator, but evaluated at ring radii.

    We compute |z|/g where:
      z = sum w(λ) * exp(i * (4π n t(r))/λ)
      g = sum w(λ)

    This produces a scalar in [0,1] that predicts how much high-order fringes
    wash out due to finite bandwidth / multi-peak SPD.
    """
    from newton_rings_torch.light_sources import rebuild_spd_from_meta  # local import

    meta = sim_params.get("light_spectrum_meta", None)
    if not isinstance(meta, dict) or not meta:
        return {"spectrum_meta": None, "per_order": []}

    wl, w_s = rebuild_spd_from_meta(meta)
    w_s = np.maximum(w_s.astype(np.float64), 0.0)
    w_s = w_s / (float(np.sum(w_s)) + 1e-12)

    n = float(sim_params["refractive_index"])
    t0 = float(sim_params["t0_m"])
    phi0 = float(sim_params["phase_offset_rad"])
    V = float(sim_params.get("visibility", 1.0))
    pix = float(sim_params["pixel_size_m"])

    # Use equivalent radius for astigmatic cases
    rings = ring_axes.get("rings", []) if isinstance(ring_axes, dict) else []
    mags = []
    for r in rings:
        m = int(r.get("m", 0))
        r_eq_px = float(r.get("r_eq_px", np.nan))
        if not np.isfinite(r_eq_px) or m <= 0:
            continue
        rr_m = r_eq_px * pix
        # For radial proxy, use t(r)=t0 + r^2/(2R_eff) with R_eff derived from r^2 relation:
        # r_eq^2 ≈ (m λ R_eff)/n -> R_eff ≈ n r_eq^2 /(m λ)
        lam_ref = float(sim_params.get("white_center_wavelength_m", sim_params.get("wavelength_m", 5.5e-7)))
        R_eff = (n * (rr_m**2)) / (max(m, 1) * max(lam_ref, 1e-12))
        t = t0 + (rr_m * rr_m) / (2.0 * max(R_eff, 1e-12))
        phase_coeff = (4.0 * np.pi * n) * t
        z = np.sum(w_s * np.exp(1j * (phase_coeff / np.maximum(wl, 1e-12) + phi0)))
        mag = float(np.abs(z))
        mags.append({"m": m, "coherence_mag": float(np.clip(mag, 0.0, 1.0)), "visibility_eff": float(np.clip(V * mag, 0.0, 1.0))})

    return {"spectrum_meta": meta, "per_order": mags}


def count_rings_in_fov(
    sim_params: Dict[str, Any],
    pixel_size_m: float,
    r_px_min: float,
    r_px_max: float,
    m_max: int,
) -> int:
    """Count the number of rings visible within the field of view."""
    rr = compute_ring_radii_px(sim_params, pixel_size_m=pixel_size_m, m_max=m_max)
    count = 0
    for ring in rr["rings"]:
        rpx = float(ring["r_px"])
        if r_px_min <= rpx <= r_px_max:
            count += 1
    return count
