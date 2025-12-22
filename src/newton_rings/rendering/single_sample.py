"""
Single sample rendering for Newton's Rings dataset generation.

Handles complete rendering workflow for individual samples.

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

from newton_rings.config_utils import unflatten
from newton_rings.core.simulator_base import ImageSpec, NewtonRingsSimulator
from newton_rings.io_utils import ensure_dir, save_png_uint
from newton_rings.label_builder import (
    domains_from_sim_params,
    fft_log_spectrum_uint8,
    fft_log_spectrum_from_raw_uint8,
    obs_meta_from_sim_params,
)
from newton_rings.rendering.constraints import enforce_constraints
from newton_rings.rendering.params_builder import build_sample_params
from newton_rings.rendering.sequence import render_sequence
from newton_rings.ring_radii import (
    coherence_magnitude_by_order,
    compute_ring_radii_px,
    compute_ring_radii_px_axes,
)
from newton_rings.measurability import summarize_fringe_measurability


def render_one_sample(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Render a single sample (used in both serial and parallel execution).
    
    Args:
        task: Dict containing all parameters for rendering
    
    Returns:
        Label dict for the rendered sample
    """
    out_dir = Path(task["out_dir"])
    split = str(task["split"])  # Format: "domain/train" or legacy "train"
    i = int(task["local_index"])
    
    # Handle new domain structure: "domain/split_type" -> save to "domain/split_type/"
    if "/" in split:
        domain_name, split_type = split.split("/", 1)
        save_split_path = f"{domain_name}/{split_type}"
    else:
        # Legacy format
        save_split_path = split
    sample_seed = int(task["seed"])
    layer = str(task["layer"]).upper()
    save_maps = bool(task["save_maps"])
    policy = str(task.get("policy", "unknown"))
    tracks = tuple(str(x).lower() for x in (task.get("tracks") or ("srgb",)))

    # Initialize simulator
    img_cfg = task["image_spec"]
    image = ImageSpec(
        height=int(img_cfg["height"]),
        width=int(img_cfg["width"]),
        pixel_size_m=float(img_cfg["pixel_size_m"]),
        bit_depth=int(img_cfg.get("bit_depth", 8)),
        gamma=float(img_cfg.get("gamma", 1.0)),
    )
    sim = NewtonRingsSimulator(image=image)

    # Build parameters
    rng = np.random.default_rng(sample_seed)
    flat_sample = dict(task["flat_sample"])
    meta = dict(task["meta"])
    sim_params = build_sample_params(flat_sample, meta, image.height, image.width, rng)

    # Assign camera instance id
    cam_cfg = meta.get("_cfg_camera", {}) or {}
    inst_cfg = (cam_cfg.get("instances", {}) or {}) if isinstance(cam_cfg, dict) else {}
    if bool(inst_cfg.get("enable", False)):
        ids_map = inst_cfg.get("split_instance_ids", {}) or {}
        
        # v4.0: Support domain structure "domain/split_type"
        # Try domain name first, then legacy split name, then default
        if "/" in split:
            domain_name = split.split("/", 1)[0]
            allowed = ids_map.get(domain_name, None)
        else:
            allowed = None
        
        if allowed is None:
            allowed = ids_map.get(split, ids_map.get("default", None))
        
        if allowed is None:
            num_inst = int(inst_cfg.get("num_instances", 1))
            allowed = list(range(max(1, num_inst)))
        sim_params["camera_instance_id"] = int(rng.choice(np.array(allowed, dtype=np.int64)))
    else:
        sim_params["camera_instance_id"] = int(inst_cfg.get("default_instance_id", 0))

    # Apply constraints
    enforce_constraints(
        flat_sample=flat_sample,
        sim_params=sim_params,
        meta=meta,
        cfg=task["cfg"],
        params_cfg=task["params_cfg"],
        rng=rng,
        pixel_size_m=image.pixel_size_m,
    )

    # Render image(s)
    sim_meta_out: Dict[str, Any] = {}
    if tracks == ("srgb",) and str(sim_params.get("camera_mode", "gray")).lower() in ("gray", "grayscale"):
        # Grayscale mode: render single-channel image, save to images_srgb/
        img_uint, maps = sim.render(sim_params, rng=rng, layer=layer, return_maps=save_maps)
        rel_img = Path("images_srgb") / save_split_path / f"{i:06d}.png"
        ensure_dir(out_dir / "images_srgb" / save_split_path)
        save_png_uint(img_uint, out_dir / rel_img)
        images_out = {"srgb": str(rel_img).replace("\\", "/")}
    else:
        outs, maps = sim.render_tracks(sim_params, rng=rng, tracks=tracks, layer=layer, return_maps=save_maps)
        images_out = {}
        if "raw" in tracks and "raw" in outs:
            rel_raw = Path("images_raw") / save_split_path / f"{i:06d}.png"
            save_png_uint(outs["raw"], out_dir / rel_raw)
            images_out["raw"] = str(rel_raw).replace("\\", "/")
        if "srgb" in tracks and "srgb" in outs:
            rel_srgb = Path("images_srgb") / save_split_path / f"{i:06d}.png"
            save_png_uint(outs["srgb"], out_dir / rel_srgb)
            images_out["srgb"] = str(rel_srgb).replace("\\", "/")
        rel_img = Path(images_out.get("srgb", next(iter(images_out.values()), "")))

        meta_out = outs.get("_meta", {}) if isinstance(outs, dict) else {}
        if isinstance(meta_out, dict) and meta_out:
            sim_meta_out = dict(meta_out)
            sim_params["light_spectrum_meta"] = meta_out.get("light_spectrum")
            sim_params["camera_response_id"] = meta_out.get("camera_response_id")
            sim_params["camera_response_source"] = meta_out.get("camera_response_source")
            sim_params["camera_response_sha256"] = meta_out.get("camera_response_sha256")

    # Track-FFT: Only fft_phy (physics-clean from RAW)
    has_fft_phy = "fft_phy" in tracks
    
    # Get RAW source for FFT computation
    raw_src = None
    if "outs" in dir() and isinstance(outs, dict):
        raw_src = outs.get("raw")
    
    # FFT from RAW (physics-clean, no demosaic artifacts)
    if has_fft_phy and raw_src is not None:
        fft_phy_img = fft_log_spectrum_from_raw_uint8(np.asarray(raw_src))
        rel_fft_phy = Path("images_fft_phy") / save_split_path / f"{i:06d}.png"
        save_png_uint(fft_phy_img, out_dir / rel_fft_phy)
        images_out["fft_phy"] = str(rel_fft_phy).replace("\\", "/")

    # Build label
    label = {
        "split": split,
        "index": int(i),
        "seed": int(sample_seed),
        "image": str(rel_img).replace("\\", "/"),
        "images": images_out,
        "layer": layer,
        "policy": policy,
        "params_flat": flat_sample,
        "params": unflatten(flat_sample),
        "sim_params": sim_params,
        "ring_radii_px": compute_ring_radii_px(sim_params, pixel_size_m=image.pixel_size_m, m_max=30),
    }

    # v3: diagnosable domains + observation semantics
    label["domains"] = domains_from_sim_params(sim_params, image_rel=label["image"])
    label["obs_meta"] = obs_meta_from_sim_params(sim_params, sim_meta_out=sim_meta_out)
    
    # FFT track metadata
    if "fft_phy" in images_out:
        label["obs_meta"]["fft_phy"] = {
            "source_track": "raw",
            "representation": "log_spectrum_uint8",
            "normalization": "per_image_percentile_clip(1,99.5)",
            "note": "Physics-clean spectrum from RAW (no demosaic artifacts)",
        }

    # T4: fringe detection GT
    cons = (task.get("cfg", {}) or {}).get("constraints", {}) or {}
    r_px_min = float(cons.get("r_px_min", 0.0))
    r_px_max = float(cons.get("r_px_max", 0.48 * min(sim_params["image_height"], sim_params["image_width"])))
    m_max_t4 = int(cons.get("m_max", 40))
    ring_axes = compute_ring_radii_px_axes(sim_params, pixel_size_m=image.pixel_size_m, m_max=m_max_t4)
    rings_in_fov = []
    for rr in ring_axes["rings"]:
        r_eq = float(rr.get("r_eq_px", -1.0))
        if r_px_min <= r_eq <= r_px_max:
            rings_in_fov.append(rr)
    label["fringe_gt"] = {
        "r_px_min": float(r_px_min),
        "r_px_max": float(r_px_max),
        "m_max": int(m_max_t4),
        "rings_in_fov": rings_in_fov,
    }

    try:
        label["fringe_gt"]["coherence"] = coherence_magnitude_by_order(sim_params, ring_axes=ring_axes)
    except Exception:
        label["fringe_gt"]["coherence"] = None
    # v3+: measurability stratification (visibility × coherence)
    try:
        label["fringe_gt"]["measurability"] = summarize_fringe_measurability(
            fringe_gt=label["fringe_gt"],
            coherence=label["fringe_gt"].get("coherence"),
        )
    except Exception:
        label["fringe_gt"]["measurability"] = {"bin": "unknown"}

    # Track-Sequence (optional)
    ds_cfg = (task.get("cfg", {}) or {}).get("dataset", {}) or {}
    seq_cfg = ds_cfg.get("sequence", {}) or {}
    seq_enable = bool(seq_cfg.get("enable", False)) or (int(seq_cfg.get("length", 1)) > 1)
    if seq_enable:
        label["sequences"] = render_sequence(
            sim=sim,
            sim_params=sim_params,
            task=task,
            sample_seed=sample_seed,
            split=split,
            i=i,
            layer=layer,
            tracks=tracks,
            out_dir=out_dir,
            rng=rng,
        )

    # Save optional GT maps
    if save_maps:
        maps_dir = out_dir / "maps" / save_split_path
        ensure_dir(maps_dir)
        np.save(out_dir / maps_dir / f"{i:06d}_t.npy", maps["t_m"])
        np.save(out_dir / maps_dir / f"{i:06d}_phi.npy", maps["phi_rad"])
        if "ideal01" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal01"])
        elif "ideal_rgb01" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal_rgb01"])

    return label
