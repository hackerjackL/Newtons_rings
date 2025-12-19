"""
Sequence rendering for temporal Newton's Rings datasets.

Generates time-series of images with controlled parameter drift.

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from newton_rings.core.simulator_base import NewtonRingsSimulator
from newton_rings.io_utils import save_png_uint


def render_sequence(
    sim: NewtonRingsSimulator,
    sim_params: Dict[str, Any],
    task: Dict[str, Any],
    sample_seed: int,
    split: str,
    i: int,
    layer: str,
    tracks: Tuple[str, ...],
    out_dir: Path,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Render a temporal sequence of Newton's rings images.
    
    Args:
        sim: Simulator instance
        sim_params: Base simulation parameters
        task: Task configuration
        sample_seed: Random seed for this sample
        split: Dataset split name
        i: Sample index
        layer: Rendering layer
        tracks: Output tracks to render
        out_dir: Output directory
        rng: Random number generator
    
    Returns:
        Sequence metadata dict for label
    """
    ds_cfg = (task.get("cfg", {}) or {}).get("dataset", {}) or {}
    seq_cfg = ds_cfg.get("sequence", {}) or {}
    
    length = int(seq_cfg.get("length", 1))
    length = int(max(1, min(length, int(seq_cfg.get("max_length", length)))))
    dt = float(seq_cfg.get("dt", 1.0))
    drift = seq_cfg.get("drift", {}) or {}

    def _random_walk(sigma: float) -> np.ndarray:
        """Generate 1D random walk trajectory."""
        sigma = float(max(0.0, sigma))
        if length <= 1 or sigma <= 0:
            return np.zeros((length,), dtype=np.float64)
        steps = rng.normal(loc=0.0, scale=sigma, size=(length - 1,)).astype(np.float64)
        return np.concatenate([np.zeros((1,), dtype=np.float64), np.cumsum(steps)], axis=0)

    # Generate drift trajectories
    dx_rw = _random_walk(float(drift.get("center_dx_px_sigma", 0.15)))
    dy_rw = _random_walk(float(drift.get("center_dy_px_sigma", 0.15)))
    t0_rw = _random_walk(float(drift.get("t0_m_sigma", 2.0e-8)))
    phi_rw = _random_walk(float(drift.get("phase_offset_rad_sigma", 0.05)))

    # Lock light source configuration for sequence consistency
    spd_meta = sim_params.get("light_spectrum_meta", None)
    light_cfg_locked = sim_params.get("light_cfg", None)
    if isinstance(light_cfg_locked, dict) and isinstance(spd_meta, dict):
        if str(light_cfg_locked.get("mode", "")).lower() == "family":
            fam = dict(light_cfg_locked.get("family", {}) or {})
            fam["sampled"] = {
                "center_nm": float(spd_meta.get("center_nm", float(spd_meta.get("center_m", 5.5e-7) * 1e9))),
                "fwhm_nm": float(spd_meta.get("fwhm_nm", float(spd_meta.get("fwhm_m", 2.0e-8) * 1e9))),
                "num_peaks": int(spd_meta.get("num_peaks", 1)),
                "peaks_nm": spd_meta.get("peaks_nm", None),
                "peaks_amp": spd_meta.get("peaks_amp", None),
            }
            light_cfg_locked = dict(light_cfg_locked)
            light_cfg_locked["family"] = fam

    # Determine output tracks for sequence
    seq_tracks = []
    if "raw" in tracks:
        seq_tracks.append("raw")
    if "srgb" in tracks:
        seq_tracks.append("srgb")
    if not seq_tracks:
        seq_tracks = ["srgb"]

    seq_paths: Dict[str, List[str]] = {k: [] for k in seq_tracks}
    seq_frame_params: List[Dict[str, Any]] = []
    
    # Base values for drift
    base_dx = float(sim_params.get("center_dx_px", 0.0))
    base_dy = float(sim_params.get("center_dy_px", 0.0))
    base_t0 = float(sim_params.get("t0_m", 0.0))
    base_phi = float(sim_params.get("phase_offset_rad", 0.0))

    # Render each frame
    for t_idx in range(length):
        # Build frame-specific parameters with drift
        sp_f = dict(sim_params)
        sp_f["center_dx_px"] = float(base_dx + float(dx_rw[t_idx]))
        sp_f["center_dy_px"] = float(base_dy + float(dy_rw[t_idx]))
        sp_f["t0_m"] = float(base_t0 + float(t0_rw[t_idx]))
        sp_f["phase_offset_rad"] = float((base_phi + float(phi_rw[t_idx])) % (2.0 * np.pi))
        if isinstance(light_cfg_locked, dict):
            sp_f["light_cfg"] = light_cfg_locked
        
        # Frame-specific RNG
        rng_f = np.random.default_rng(int(sample_seed) + 10007 * int(t_idx) + 17)

        # Render frame
        outs_f, _maps_f = sim.render_tracks(
            sp_f,
            rng=rng_f,
            tracks=tuple(seq_tracks),
            layer=layer,
            return_maps=False
        )
        
        # Save frame images
        for trk in seq_tracks:
            if trk not in outs_f:
                continue
            rel = Path(f"sequences_{trk}") / split / f"{i:06d}" / f"{t_idx:04d}.png"
            save_png_uint(outs_f[trk], out_dir / rel)
            seq_paths[trk].append(str(rel).replace("\\", "/"))

        # Record frame parameters
        seq_frame_params.append({
            "t": int(t_idx),
            "time": float(t_idx) * float(dt),
            "center_dx_px": float(sp_f["center_dx_px"]),
            "center_dy_px": float(sp_f["center_dy_px"]),
            "t0_m": float(sp_f["t0_m"]),
            "phase_offset_rad": float(sp_f["phase_offset_rad"]),
        })

    return {
        "length": int(length),
        "dt": float(dt),
        "tracks": seq_paths,
        "frame_params": seq_frame_params,
    }
