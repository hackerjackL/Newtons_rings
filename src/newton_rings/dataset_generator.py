"""
Dataset generation logic for Newton's Rings benchmark.

Contains the core generation functions:
- Pool-then-split strategy for leakage-safe data generation
- Parallel and serial sample rendering
- Manifest and label file writing

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from tqdm import tqdm

from newton_rings.config_utils import (
    dataset_tracks,
    effective_camera_cfg,
    effective_light_cfg,
    effective_optics_cfg,
    effective_params_cfg,
    get_split_overrides,
    get_split_policy,
    group_splits_by_policy,
)
from newton_rings.io_utils import append_jsonl, ensure_dir
from newton_rings.sample_renderer import render_one_sample
from newton_rings.sampling import sample_params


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

    # v3: optional named_splits for multi-domain tests
    named_splits = ds.get("named_splits", None)
    if isinstance(named_splits, dict) and named_splits:
        counts = {str(k): int(v) for k, v in named_splits.items()}
        splits = list(counts.keys())
    else:
        counts = {
            "train": int(ds["num_train"]),
            "val": int(ds["num_val"]),
            "test": int(ds["num_test"])
        }
        splits = ["train", "val", "test"]

    tracks = dataset_tracks(cfg)

    # Clear old labels and create directories
    for sp in splits:
        p = out_dir / "labels" / f"{sp}.jsonl"
        if p.exists():
            p.unlink()
        ensure_dir(out_dir / "images" / sp)
        if "raw" in tracks:
            ensure_dir(out_dir / "images_raw" / sp)
        if "srgb" in tracks:
            ensure_dir(out_dir / "images_srgb" / sp)
        if "fft" in tracks:
            ensure_dir(out_dir / "images_fft" / sp)

    # Check if per-split params overrides exist
    has_params_split_overrides = any(
        isinstance(get_split_overrides(cfg, sp).get("params", None), dict) 
        for sp in splits
    )

    groups = group_splits_by_policy(cfg, splits) if not has_params_split_overrides else {}
    sampling_method = str(cfg["sampling"].get("method", "sobol"))

    # Split-independent generation path (when params ranges differ by split)
    if has_params_split_overrides:
        for sp in splits:
            n_total = int(counts.get(sp, 0))
            if n_total <= 0:
                continue

            params_cfg = effective_params_cfg(cfg, sp)
            flat_params, meta = sample_params(
                n=n_total,
                method=sampling_method,
                seed=int(cfg["seed"]) + 7777 + (abs(hash(sp)) % 1000000),
                param_cfg=params_cfg,
            )
            meta = dict(meta)
            meta["image"] = {"pixel_size_m": float(image_spec["pixel_size_m"])}
            meta["_cfg_camera"] = effective_camera_cfg(cfg, sp)
            meta["_cfg_light"] = effective_light_cfg(cfg, sp)
            meta["_cfg_optics"] = effective_optics_cfg(cfg, sp)
            meta["_seed_base"] = int(cfg.get("seed", 12345))

            base_rng = np.random.default_rng(int(cfg["seed"]) + 99991 + (abs(hash(sp)) % 1000000))
            per_sample_seeds = base_rng.integers(0, 2**31 - 1, size=n_total, dtype=np.int64)

            tasks: List[Dict[str, Any]] = []
            for i_local in range(n_total):
                flat_sample = {k: float(v[i_local]) for k, v in flat_params.items()}
                tasks.append({
                    "out_dir": str(out_dir),
                    "split": sp,
                    "local_index": int(i_local),
                    "seed": int(per_sample_seeds[i_local]),
                    "image_spec": image_spec,
                    "cfg": cfg,
                    "params_cfg": params_cfg,
                    "flat_sample": flat_sample,
                    "meta": meta,
                    "layer": layer,
                    "save_maps": save_maps,
                    "policy": get_split_policy(cfg, sp),
                    "tracks": tracks,
                })

            if workers and int(workers) > 1:
                with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                    it = ex.map(render_one_sample, tasks, chunksize=32)
                    for label in tqdm(it, total=len(tasks), desc=f"generate_split:{sp}", ncols=100):
                        append_jsonl(out_dir / "labels" / f"{label['split']}.jsonl", label)
            else:
                for task in tqdm(tasks, desc=f"generate_split:{sp}", ncols=100):
                    label = render_one_sample(task)
                    append_jsonl(out_dir / "labels" / f"{label['split']}.jsonl", label)
        return

    # Generate pools per policy, then assign to splits (default, leakage-safe)
    for pol, pol_splits in groups.items():
        n_total = sum(counts[s] for s in pol_splits)
        if n_total <= 0:
            continue

        params_cfg = effective_params_cfg(cfg, pol_splits[0])
        flat_params, meta = sample_params(
            n=n_total,
            method=sampling_method,
            seed=int(cfg["seed"]) + (0 if pol == "iid" else 1234567),
            param_cfg=params_cfg,
        )
        
        meta = dict(meta)
        meta["image"] = {"pixel_size_m": float(image_spec["pixel_size_m"])}
        meta["_cfg_camera"] = effective_camera_cfg(cfg, pol_splits[0])
        meta["_cfg_light"] = effective_light_cfg(cfg, pol_splits[0])
        meta["_cfg_optics"] = effective_optics_cfg(cfg, pol_splits[0])
        meta["_seed_base"] = int(cfg.get("seed", 12345))

        base_rng = np.random.default_rng(int(cfg["seed"]) + (99991 if pol == "iid" else 199991))
        per_sample_seeds = base_rng.integers(0, 2**31 - 1, size=n_total, dtype=np.int64)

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
                    "params_cfg": effective_params_cfg(cfg, s),
                    "flat_sample": flat_sample,
                    "meta": dict(meta, **{
                        "_cfg_camera": effective_camera_cfg(cfg, s),
                        "_cfg_light": effective_light_cfg(cfg, s),
                        "_cfg_optics": effective_optics_cfg(cfg, s),
                    }),
                    "layer": layer,
                    "save_maps": save_maps,
                    "policy": get_split_policy(cfg, s),
                    "tracks": tracks,
                }
                tasks.append(task)
                cursor += 1

        if workers and int(workers) > 1:
            with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                it = ex.map(render_one_sample, tasks, chunksize=32)
                for label in tqdm(it, total=len(tasks), desc=f"generate_pool:{pol}", ncols=100):
                    append_jsonl(out_dir / "labels" / f"{label['split']}.jsonl", label)
        else:
            for task in tqdm(tasks, desc=f"generate_pool:{pol}", ncols=100):
                label = render_one_sample(task)
                append_jsonl(out_dir / "labels" / f"{label['split']}.jsonl", label)
