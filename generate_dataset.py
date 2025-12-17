#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Newton's Rings Dataset Generator

Generates simulated Newton's rings images with:
- Configurable physical parameters (curvature radius, wavelength, refractive index)
- Multiple light source modes (monochrome, narrowband, white)
- Realistic imaging degradations (blur, noise, vignetting, occlusion)
- Complete ground truth labels in JSONL format
- Support for IID/OOD split policies

Usage:
    python generate_dataset.py --config configs/vis512_narrowband.yaml
    python generate_dataset.py --config configs/vis512_ood.yaml --workers 4

Output structure:
    output_dir/
    ├── images/{train,val,test}/*.png
    ├── labels/{train,val,test}.jsonl
    ├── dataset_config_resolved.yaml
    └── manifest.json

Author: Anonymous
License: MIT
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml
from tqdm import tqdm

# Add src/ to path for package imports without installation
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from newton_rings.io_utils import append_jsonl, dump_yaml, ensure_dir, save_png_uint  # noqa: E402
from newton_rings.sampling import sample_params  # noqa: E402
from newton_rings.simulator import ImageSpec, NewtonRingsSimulator  # noqa: E402


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load and parse a YAML configuration file."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _merge_cfg(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep merge override dict into base dict.
    
    Nested dictionaries are merged recursively.
    """
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_cfg(out[k], v)
        else:
            out[k] = v
    return out


def _get_split_policy(cfg: Dict[str, Any], split: str) -> str:
    """
    Get the data distribution policy for a split.
    
    Supports two formats:
    - dataset.split_policy: "iid" | "ood" (applies to all splits)
    - dataset.split_policy: {train: iid, val: ood, test: ood} (per-split)
    
    Returns:
        "iid" or "ood"
    """
    pol = cfg.get("dataset", {}).get("split_policy", "iid")
    if isinstance(pol, dict):
        return str(pol.get(split, pol.get("default", "iid"))).lower()
    return str(pol).lower()


def _effective_params_cfg(cfg: Dict[str, Any], split: str) -> Dict[str, Any]:
    """
    Get effective parameter configuration for a split.
    
    For OOD splits, merges ood_overrides into base params.
    """
    base_params = cfg.get("params", {}) or {}
    if _get_split_policy(cfg, split) == "ood":
        return _merge_cfg(base_params, cfg.get("ood_overrides", {}) or {})
    return base_params


def _group_splits_by_policy(cfg: Dict[str, Any], splits: Iterable[str]) -> Dict[str, List[str]]:
    """
    Group splits by their distribution policy.
    
    Returns:
        Dict mapping policy ("iid"/"ood") to list of splits
        e.g., {"iid": ["train"], "ood": ["val", "test"]}
    """
    out: Dict[str, List[str]] = {}
    for sp in splits:
        pol = _get_split_policy(cfg, sp)
        out.setdefault(pol, []).append(sp)
    return out


def _unflatten(flat: Dict[str, float]) -> Dict[str, Any]:
    """
    Convert flattened parameter dict to nested structure.
    
    Example:
        {"a.b.c": 1.0} -> {"a": {"b": {"c": 1.0}}}
    """
    out: Dict[str, Any] = {}
    for k, v in flat.items():
        node = out
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = float(v)
    return out


def _build_sample_params(
    flat_sample: Dict[str, float],
    meta: Dict[str, Any],
    img_h: int,
    img_w: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Build simulator parameters from sampled values and meta-configuration.
    
    Handles:
    - Center offset sampling
    - Occlusion parameters
    - Light mode specific parameters
    - Camera simulation parameters
    """
    p = dict(flat_sample)

    # Center offset (random within max_abs bounds)
    max_abs = float(meta.get("center_offset_px", {}).get("max_abs", 0.0))
    dx = float(rng.uniform(-max_abs, max_abs)) if max_abs > 0 else 0.0
    dy = float(rng.uniform(-max_abs, max_abs)) if max_abs > 0 else 0.0

    # Occlusion meta-parameters
    occ = meta.get("occlusion", {})
    occ_prob = float(occ.get("probability", 0.0))
    num_blobs = occ.get("num_blobs", {})
    radius_px = occ.get("radius_px", {})

    # Light source configuration
    light_cfg = meta.get("_cfg_light", {}) or {}
    light_mode = str(light_cfg.get("mode", "narrowband")).lower()

    # Reference wavelength depends on light mode
    if light_mode in ("monochrome", "mono"):
        lam_ref = float(light_cfg.get("monochrome", {}).get("wavelength_m", p.get("wavelength_m", 5.5e-7)))
    elif light_mode in ("white", "white_spectrum", "broadband"):
        lam_ref = float(p.get("white_center_wavelength_m", p.get("wavelength_m", 5.5e-7)))
    else:
        lam_ref = float(p.get("wavelength_m", 5.5e-7))

    params = {
        # Light source
        "light_mode": light_mode,
        "wavelength_m": lam_ref,
        
        # Physical parameters
        "refractive_index": p["refractive_index"],
        "curvature_radius_m": p["curvature_radius_m"],
        "t0_m": p["t0_m"],
        "phase_offset_rad": p["phase_offset_rad"],
        "visibility": p["visibility"],
        
        # Intensity scaling
        "intensity_base": p.get("intensity_base", 0.0),
        "intensity_contrast": p.get("intensity_contrast", 1.0),
        
        # Illumination
        "illumination_gx": p.get("illumination_gradient.gx", 0.0),
        "illumination_gy": p.get("illumination_gradient.gy", 0.0),
        "illumination_radial": p.get("illumination_gradient.radial", 0.0),
        "vignetting_strength": p.get("vignetting_strength", 0.0),
        
        # Imaging
        "blur_sigma_px": p.get("blur_sigma_px", 0.0),
        "center_dx_px": dx,
        "center_dy_px": dy,
        
        # Camera noise model
        "photons_per_pixel": p.get("photons_per_pixel", 1000.0),
        "read_noise_e": p.get("read_noise_e", 0.0),
        "dark_offset": p.get("dark_offset", 0.0),
        "saturation_level": p.get("saturation_level", 1.0),
        
        # Occlusion
        "occlusion_probability": occ_prob,
        "occlusion_num_blobs_min": int(num_blobs.get("min", 0)),
        "occlusion_num_blobs_max": int(num_blobs.get("max", 0)),
        "occlusion_radius_px_min": int(radius_px.get("min", 0)),
        "occlusion_radius_px_max": int(radius_px.get("max", 0)),
        
        # Image metadata
        "pixel_size_m": float(meta.get("image", {}).get("pixel_size_m", np.nan)),
        "image_height": int(img_h),
        "image_width": int(img_w),
    }

    # White light specific parameters
    if light_mode in ("white", "white_spectrum", "broadband"):
        white_cfg = light_cfg.get("white", {}) or {}
        params["white_center_wavelength_m"] = float(p.get("white_center_wavelength_m", lam_ref))
        params["white_fwhm_m"] = float(p.get("white_fwhm_m", white_cfg.get("fwhm_m", 2.0e-7)))
        params["white_num_samples"] = int(white_cfg.get("num_wavelength_samples", 21))

    # Camera auto-exposure
    cam = meta.get("_cfg_camera", {})
    if isinstance(cam, dict) and cam:
        params["auto_exposure"] = bool(cam.get("auto_exposure", False))
        params["target_mean"] = float(cam.get("target_mean", 0.45))
        params["max_gain"] = float(cam.get("max_gain", 8.0))
    
    return params


def _compute_ring_radii_px(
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


def _render_one_sample(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Render a single sample (used in both serial and parallel execution).
    
    Args:
        task: Dict containing all parameters for rendering
    
    Returns:
        Label dict for the rendered sample
    """
    out_dir = Path(task["out_dir"])
    split = str(task["split"])
    i = int(task["local_index"])
    sample_seed = int(task["seed"])
    layer = str(task["layer"]).upper()
    save_maps = bool(task["save_maps"])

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
    sim_params = _build_sample_params(flat_sample, meta, image.height, image.width, rng)

    # Apply constraints (ensure visible rings)
    _enforce_constraints(
        flat_sample=flat_sample,
        sim_params=sim_params,
        meta=meta,
        cfg=task["cfg"],
        params_cfg=task["params_cfg"],
        rng=rng,
        pixel_size_m=image.pixel_size_m,
    )

    # Render image
    img_uint, maps = sim.render(sim_params, rng=rng, layer=layer, return_maps=save_maps)

    # Save image
    rel_img = Path("images") / split / f"{i:06d}.png"
    save_png_uint(img_uint, out_dir / rel_img)

    # Build label
    label = {
        "split": split,
        "index": int(i),
        "seed": int(sample_seed),
        "image": str(rel_img).replace("\\", "/"),
        "layer": layer,
        "params_flat": flat_sample,
        "params": _unflatten(flat_sample),
        "sim_params": sim_params,
        "ring_radii_px": _compute_ring_radii_px(sim_params, pixel_size_m=image.pixel_size_m, m_max=30),
    }

    # Save optional GT maps
    if save_maps:
        maps_dir = out_dir / "maps" / split
        ensure_dir(maps_dir)
        np.save(out_dir / maps_dir / f"{i:06d}_t.npy", maps["t_m"])
        np.save(out_dir / maps_dir / f"{i:06d}_phi.npy", maps["phi_rad"])
        np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal01"])

    return label


def _count_rings_in_fov(
    sim_params: Dict[str, Any],
    pixel_size_m: float,
    r_px_min: float,
    r_px_max: float,
    m_max: int,
) -> int:
    """Count the number of rings visible within the field of view."""
    rr = _compute_ring_radii_px(sim_params, pixel_size_m=pixel_size_m, m_max=m_max)
    count = 0
    for ring in rr["rings"]:
        rpx = float(ring["r_px"])
        if r_px_min <= rpx <= r_px_max:
            count += 1
    return count


def _enforce_constraints(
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

    # Curvature radius range from config
    R_min = float(params_cfg["curvature_radius_m"]["min"])
    R_max = float(params_cfg["curvature_radius_m"]["max"])

    # Fringe count constraint: N ≈ n × r_max² / (λ × R)
    enforce_fc = bool(cons.get("enforce_fringe_count", False))
    fc_min = float(cons.get("fringe_count_min", 10))
    fc_max = float(cons.get("fringe_count_max", 120))
    lam = float(sim_params.get("white_center_wavelength_m", sim_params["wavelength_m"]))
    n = float(sim_params["refractive_index"])
    r_m_max = float(r_px_max) * float(pixel_size_m)

    for _ in range(max_tries):
        # Check ring visibility constraint
        ok = _count_rings_in_fov(sim_params, pixel_size_m, r_px_min, r_px_max, m_max) >= min_rings
        
        # Check fringe count constraint
        if enforce_fc:
            R_now = float(sim_params["curvature_radius_m"])
            fringe_count = (n * (r_m_max**2)) / (max(lam, 1e-12) * max(R_now, 1e-12))
            ok = ok and (fc_min <= fringe_count <= fc_max)
        
        if ok:
            return

        # Resample R (keep other parameters fixed)
        R_new = float(rng.uniform(R_min, R_max))
        flat_sample["curvature_radius_m"] = R_new
        sim_params["curvature_radius_m"] = R_new

    # If still unsatisfied after max_tries, proceed with current values
    # (configuration should be tuned to avoid this)


def generate_split(
    split: str,
    n: int,
    cfg: Dict[str, Any],
    out_dir: Path,
    seed_offset: int,
) -> None:
    """
    Generate a single split (deprecated, use generate_dataset_once_then_split).
    """
    img_cfg = cfg["image"]
    image = ImageSpec(
        height=int(img_cfg["height"]),
        width=int(img_cfg["width"]),
        pixel_size_m=float(img_cfg["pixel_size_m"]),
        bit_depth=int(img_cfg.get("bit_depth", 8)),
        gamma=float(img_cfg.get("gamma", 1.0)),
    )
    sim = NewtonRingsSimulator(image=image)

    layer = str(cfg["dataset"].get("save_layer", "L2")).upper()
    save_maps = bool(cfg["dataset"].get("save_gt_maps", False))
    sampling_method = str(cfg["sampling"].get("method", "sobol"))

    params_cfg = _effective_params_cfg(cfg, split)
    flat_params, meta = sample_params(
        n=n,
        method=sampling_method,
        seed=int(cfg["seed"]) + int(seed_offset),
        param_cfg=params_cfg,
    )
    
    meta = dict(meta)
    meta["image"] = {"pixel_size_m": float(image.pixel_size_m)}
    meta["_cfg_camera"] = cfg.get("camera", {}) or {}
    meta["_cfg_light"] = cfg.get("light", {}) or {}

    images_dir = ensure_dir(out_dir / "images" / split)
    labels_path = out_dir / "labels" / f"{split}.jsonl"
    maps_dir = out_dir / "maps" / split
    if save_maps:
        ensure_dir(maps_dir)

    # Per-sample seeds for reproducibility
    base_rng = np.random.default_rng(int(cfg["seed"]) + 99991 + int(seed_offset))
    per_sample_seeds = base_rng.integers(0, 2**31 - 1, size=n, dtype=np.int64)

    for i in tqdm(range(n), desc=f"generate:{split}", ncols=100):
        sample_seed = int(per_sample_seeds[i])
        rng = np.random.default_rng(sample_seed)

        flat_sample = {k: float(v[i]) for k, v in flat_params.items()}
        sim_params = _build_sample_params(flat_sample, meta, image.height, image.width, rng)

        _enforce_constraints(
            flat_sample=flat_sample,
            sim_params=sim_params,
            meta=meta,
            cfg=cfg,
            params_cfg=params_cfg,
            rng=rng,
            pixel_size_m=image.pixel_size_m,
        )

        img_uint, maps = sim.render(sim_params, rng=rng, layer=layer, return_maps=save_maps)

        rel_img = Path("images") / split / f"{i:06d}.png"
        save_png_uint(img_uint, out_dir / rel_img)

        label = {
            "split": split,
            "index": int(i),
            "seed": int(sample_seed),
            "image": str(rel_img).replace("\\", "/"),
            "layer": layer,
            "params_flat": flat_sample,
            "params": _unflatten(flat_sample),
            "sim_params": sim_params,
            "ring_radii_px": _compute_ring_radii_px(sim_params, pixel_size_m=image.pixel_size_m, m_max=30),
        }
        append_jsonl(labels_path, label)

        if save_maps:
            np.save(out_dir / maps_dir / f"{i:06d}_t.npy", maps["t_m"])
            np.save(out_dir / maps_dir / f"{i:06d}_phi.npy", maps["phi_rad"])
            np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal01"])


def generate_dataset_once_then_split(
    cfg: Dict[str, Any],
    out_dir: Path,
    workers: int = 1
) -> None:
    """
    Generate dataset with pool-then-split strategy.
    
    This approach:
    1. Generates a sample pool for each policy (IID/OOD)
    2. Assigns samples to splits from the pools
    3. Prevents train/val/test contamination
    
    For OOD configurations, IID and OOD pools are generated separately.
    """
    img_cfg = cfg["image"]
    image_spec = {
        "height": int(img_cfg["height"]),
        "width": int(img_cfg["width"]),
        "pixel_size_m": float(img_cfg["pixel_size_m"]),
        "bit_depth": int(img_cfg.get("bit_depth", 8)),
        "gamma": float(img_cfg.get("gamma", 1.0)),
    }
    layer = str(cfg["dataset"].get("save_layer", "L2")).upper()
    save_maps = bool(cfg["dataset"].get("save_gt_maps", False))

    ds = cfg["dataset"]
    counts = {
        "train": int(ds["num_train"]),
        "val": int(ds["num_val"]),
        "test": int(ds["num_test"])
    }
    splits = ["train", "val", "test"]

    # Clear old labels to prevent duplicate appends
    for sp in splits:
        p = out_dir / "labels" / f"{sp}.jsonl"
        if p.exists():
            p.unlink()
        ensure_dir(out_dir / "images" / sp)

    groups = _group_splits_by_policy(cfg, splits)
    sampling_method = str(cfg["sampling"].get("method", "sobol"))

    # Generate pools per policy, then assign to splits
    for pol, pol_splits in groups.items():
        n_total = sum(counts[s] for s in pol_splits)
        if n_total <= 0:
            continue

        params_cfg = _effective_params_cfg(cfg, pol_splits[0])
        flat_params, meta = sample_params(
            n=n_total,
            method=sampling_method,
            seed=int(cfg["seed"]) + (0 if pol == "iid" else 1234567),
            param_cfg=params_cfg,
        )
        
        meta = dict(meta)
        meta["image"] = {"pixel_size_m": float(image_spec["pixel_size_m"])}
        meta["_cfg_camera"] = cfg.get("camera", {}) or {}
        meta["_cfg_light"] = cfg.get("light", {}) or {}

        # Per-sample seeds (offset by policy to ensure independence)
        base_rng = np.random.default_rng(int(cfg["seed"]) + (99991 if pol == "iid" else 199991))
        per_sample_seeds = base_rng.integers(0, 2**31 - 1, size=n_total, dtype=np.int64)

        # Build task list for rendering
        split_local_index = {s: 0 for s in pol_splits}
        tasks: List[Dict[str, Any]] = []
        cursor = 0
        
        for s in pol_splits:
            for _ in range(counts[s]):
                i_local = split_local_index[s]
                split_local_index[s] += 1

                flat_sample = {k: float(v[cursor]) for k, v in flat_params.items()}
                task = {
                    "out_dir": str(out_dir),
                    "split": s,
                    "local_index": int(i_local),
                    "seed": int(per_sample_seeds[cursor]),
                    "image_spec": image_spec,
                    "cfg": cfg,
                    "params_cfg": params_cfg,
                    "flat_sample": flat_sample,
                    "meta": meta,
                    "layer": layer,
                    "save_maps": save_maps,
                }
                tasks.append(task)
                cursor += 1

        # Execute rendering (parallel or serial)
        if workers and int(workers) > 1:
            with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                it = ex.map(_render_one_sample, tasks, chunksize=32)
                for label in tqdm(it, total=len(tasks), desc=f"generate_pool:{pol}", ncols=100):
                    append_jsonl(out_dir / "labels" / f"{label['split']}.jsonl", label)
        else:
            for task in tqdm(tasks, desc=f"generate_pool:{pol}", ncols=100):
                label = _render_one_sample(task)
                append_jsonl(out_dir / "labels" / f"{label['split']}.jsonl", label)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Newton's Rings Dataset Generator"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Override output directory from config"
    )
    parser.add_argument(
        "--num_train", type=int, default=None,
        help="Override dataset.num_train (for smoke tests)"
    )
    parser.add_argument(
        "--num_val", type=int, default=None,
        help="Override dataset.num_val (for smoke tests)"
    )
    parser.add_argument(
        "--num_test", type=int, default=None,
        help="Override dataset.num_test (for smoke tests)"
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel workers (2-8 recommended on Windows)"
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = _load_yaml(cfg_path)

    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg["output_dir"])
    ensure_dir(out_dir / "labels")

    # Save resolved configuration for reproducibility
    cfg_resolved = copy.deepcopy(cfg)
    cfg_resolved["config_source"] = str(cfg_path).replace("\\", "/")
    dump_yaml(out_dir / "dataset_config_resolved.yaml", cfg_resolved)

    # Clear old labels
    for sp in ("train", "val", "test"):
        p = out_dir / "labels" / f"{sp}.jsonl"
        if p.exists():
            p.unlink()

    ds = cfg["dataset"]
    if args.num_train is not None:
        ds["num_train"] = int(args.num_train)
    if args.num_val is not None:
        ds["num_val"] = int(args.num_val)
    if args.num_test is not None:
        ds["num_test"] = int(args.num_test)

    # Generate dataset with pool-then-split strategy
    ensure_dir(out_dir / "labels")
    generate_dataset_once_then_split(cfg, out_dir, workers=int(args.workers))

    # Write manifest
    manifest = {
        "output_dir": str(out_dir).replace("\\", "/"),
        "splits": {
            "train": int(ds["num_train"]),
            "val": int(ds["num_val"]),
            "test": int(ds["num_test"]),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()
