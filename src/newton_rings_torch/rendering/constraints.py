"""
Physical constraint enforcement for Newton's Rings rendering.

Ensures generated samples meet visibility and physical requirements.

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from newton_rings_torch.ring_radii import count_rings_in_fov


def enforce_constraints(
    flat_sample: Dict[str, float],
    sim_params: Dict[str, Any],
    meta: Dict[str, Any],
    cfg: Dict[str, Any],
    params_cfg: Dict[str, Any],
    rng: np.random.Generator,
    pixel_size_m: float,
) -> None:
    """
    Enforce physical constraints on generated parameters.
    
    Constraints:
    - Minimum number of rings visible in FOV
    - Fringe count within specified range
    
    Strategy: Resample curvature radius R until constraints are satisfied.
    
    Args:
        flat_sample: Flattened parameter sample (modified in-place)
        sim_params: Simulator parameters (modified in-place)
        meta: Meta-configuration
        cfg: Full configuration dictionary
        params_cfg: Parameters configuration
        rng: NumPy random generator
        pixel_size_m: Physical pixel size (meters)
    """
    cons = cfg.get("constraints", {}) or {}
    if not bool(cons.get("enforce_rings_in_fov", False)):
        return

    strategy = str(cons.get("strategy", "resample_R")).lower()
    if strategy not in ("resample_r", "resample_all"):
        strategy = "resample_r"

    r_px_min = float(cons.get("r_px_min", 15.0))
    r_px_max = float(cons.get("r_px_max", 0.48 * min(sim_params["image_height"], sim_params["image_width"])))
    m_max = int(cons.get("m_max", 40))
    min_rings = int(cons.get("min_rings", 6))
    max_tries = int(cons.get("max_tries", 50))

    R_min = float(params_cfg["curvature_radius_m"]["min"])
    R_max = float(params_cfg["curvature_radius_m"]["max"])

    enforce_fc = bool(cons.get("enforce_fringe_count", False))
    fc_min = float(cons.get("fringe_count_min", 10))
    fc_max = float(cons.get("fringe_count_max", 120))
    lam = float(sim_params.get("white_center_wavelength_m", sim_params["wavelength_m"]))
    n = float(sim_params["refractive_index"])
    r_m_max = float(r_px_max) * float(pixel_size_m)

    for _ in range(max_tries):
        ok = count_rings_in_fov(sim_params, pixel_size_m, r_px_min, r_px_max, m_max) >= min_rings
        
        if enforce_fc:
            R_now = float(sim_params["curvature_radius_m"])
            fringe_count = (n * (r_m_max**2)) / (max(lam, 1e-12) * max(R_now, 1e-12))
            ok = ok and (fc_min <= fringe_count <= fc_max)
        
        if ok:
            return

        R_new = float(rng.uniform(R_min, R_max))
        flat_sample["curvature_radius_m"] = R_new
        sim_params["curvature_radius_m"] = R_new
