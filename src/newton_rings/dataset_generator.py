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

import copy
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
    merge_cfg,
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
    Generate dataset with domain-based structure (v4.0+).
    
    New design: Each domain has train/val/test splits, enabling:
    - Cross-domain evaluation
    - Domain adaptation experiments
    - Domain generalization studies
    - Flexible train/test combinations
    
    Structure:
    - domains: {domain_name: {train: N, val: M, test: K, policy: iid/ood}}
    - Output: {domain}/{train,val,test} splits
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

    # v4.0: domain-based structure (new)
    domains = ds.get("domains", None)
    if isinstance(domains, dict) and domains:
        # New domain-based structure
        domain_configs = {}
        all_splits = []
        
        for domain_name, domain_cfg in domains.items():
            if not isinstance(domain_cfg, dict):
                continue
            
            domain_configs[domain_name] = {
                "train": int(domain_cfg.get("train", 0)),
                "val": int(domain_cfg.get("val", 0)),
                "test": int(domain_cfg.get("test", 0)),
                "policy": str(domain_cfg.get("policy", "iid")).lower(),
            }
            
            # Create split names: {domain}/{train|val|test}
            for split_type in ["train", "val", "test"]:
                if domain_configs[domain_name][split_type] > 0:
                    split_name = f"{domain_name}/{split_type}"
                    all_splits.append(split_name)
    else:
        # Legacy: named_splits or num_train/val/test
        named_splits = ds.get("named_splits", None)
        if isinstance(named_splits, dict) and named_splits:
            # Legacy v3 format: convert to domain structure
            domain_configs = {}
            all_splits = []
            
            # Extract IID splits
            if "train" in named_splits or "val" in named_splits or "test_iid" in named_splits:
                domain_configs["iid"] = {
                    "train": int(named_splits.get("train", 0)),
                    "val": int(named_splits.get("val", 0)),
                    "test": int(named_splits.get("test_iid", 0)),
                    "policy": "iid",
                }
                for split_type in ["train", "val", "test"]:
                    if domain_configs["iid"][split_type] > 0:
                        all_splits.append(f"iid/{split_type}")
            
            # Extract OOD splits (convert test_ood_* to domain structure)
            for split_name, count in named_splits.items():
                if split_name.startswith("test_ood_"):
                    domain_name = split_name.replace("test_ood_", "")
                    domain_configs[domain_name] = {
                        "train": 0,  # Legacy: no train split
                        "val": 0,   # Legacy: no val split
                        "test": int(count),
                        "policy": "ood",
                    }
                    if domain_configs[domain_name]["test"] > 0:
                        all_splits.append(f"{domain_name}/test")
        else:
            # Legacy: simple train/val/test
            domain_configs = {
                "default": {
                    "train": int(ds.get("num_train", 0)),
                    "val": int(ds.get("num_val", 0)),
                    "test": int(ds.get("num_test", 0)),
                    "policy": "iid",
                }
            }
            all_splits = []
            for split_type in ["train", "val", "test"]:
                if domain_configs["default"][split_type] > 0:
                    all_splits.append(f"default/{split_type}")

    tracks = dataset_tracks(cfg)

    # Clear old labels and create directories for all splits
    for split_name in all_splits:
        # Split name format: "domain/train" -> label file: "domain_train.jsonl"
        label_file = split_name.replace("/", "_") + ".jsonl"
        p = out_dir / "labels" / label_file
        if p.exists():
            p.unlink()
        
        # Create image directories: images_*/{domain}/{train|val|test}
        domain_name, split_type = split_name.split("/", 1)
        if "raw" in tracks:
            ensure_dir(out_dir / "images_raw" / domain_name / split_type)
        if "srgb" in tracks:
            ensure_dir(out_dir / "images_srgb" / domain_name / split_type)

    # Generate samples for each domain
    sampling_method = str(cfg["sampling"].get("method", "sobol"))
    
    # Process each domain independently
    for domain_name, domain_cfg in domain_configs.items():
        domain_policy = domain_cfg["policy"]
        
        # Get domain-specific overrides (from domain_overrides)
        domain_overrides = ds.get("domain_overrides", {}).get(domain_name, {})
        
        # Generate splits for this domain
        for split_type in ["train", "val", "test"]:
            n_samples = domain_cfg[split_type]
            if n_samples <= 0:
                continue
            
            split_name = f"{domain_name}/{split_type}"
            
            # Build effective config for this domain
            domain_cfg_merged = merge_cfg_for_domain(cfg, domain_name, domain_overrides)
            
            # Generate samples
            generate_domain_split(
                cfg=domain_cfg_merged,
                domain_name=domain_name,
                split_type=split_type,
                split_name=split_name,
                n_samples=n_samples,
                policy=domain_policy,
                image_spec=image_spec,
                layer=layer,
                save_maps=save_maps,
                tracks=tracks,
                out_dir=out_dir,
                workers=workers,
                sampling_method=sampling_method,
                base_seed=int(cfg.get("seed", 42)),
            )


def merge_cfg_for_domain(base_cfg: Dict[str, Any], domain_name: str, domain_overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Merge domain-specific overrides into base config."""
    merged = copy.deepcopy(base_cfg)
    
    # Apply domain overrides using merge_cfg
    if domain_overrides:
        # Override light config
        if "light" in domain_overrides:
            merged["light"] = merge_cfg(merged.get("light", {}), domain_overrides["light"])
        # Override camera config
        if "camera" in domain_overrides:
            merged["camera"] = merge_cfg(merged.get("camera", {}), domain_overrides["camera"])
        # Override optics config
        if "optics" in domain_overrides:
            merged["optics"] = merge_cfg(merged.get("optics", {}), domain_overrides["optics"])
        # Override params
        if "params" in domain_overrides:
            merged["params"] = merge_cfg(merged.get("params", {}), domain_overrides["params"])
        # Override constraints
        if "constraints" in domain_overrides:
            merged["constraints"] = merge_cfg(merged.get("constraints", {}), domain_overrides["constraints"])
    
    return merged


def generate_domain_split(
    cfg: Dict[str, Any],
    domain_name: str,
    split_type: str,
    split_name: str,
    n_samples: int,
    policy: str,
    image_spec: Dict[str, Any],
    layer: str,
    save_maps: bool,
    tracks: tuple,
    out_dir: Path,
    workers: int,
    sampling_method: str,
    base_seed: int,
) -> None:
    """Generate samples for a single domain split."""
    from newton_rings.config_utils import (
        effective_camera_cfg,
        effective_light_cfg,
        effective_optics_cfg,
        effective_params_cfg,
    )
    
    # Get effective configs for this domain
    params_cfg = effective_params_cfg(cfg, split_name)
    
    # Sample parameters
    import hashlib
    # Use stable hash for reproducibility across runs/platforms
    split_hash = int(hashlib.md5(split_name.encode("utf-8")).hexdigest(), 16)
    flat_params, meta = sample_params(
        n=n_samples,
        method=sampling_method,
        seed=base_seed + split_hash % 1000000,
        param_cfg=params_cfg,
    )
    
    meta = dict(meta)
    meta["image"] = {"pixel_size_m": float(image_spec["pixel_size_m"])}
    meta["_cfg_camera"] = effective_camera_cfg(cfg, split_name)
    meta["_cfg_light"] = effective_light_cfg(cfg, split_name)
    meta["_cfg_optics"] = effective_optics_cfg(cfg, split_name)
    meta["_seed_base"] = base_seed
    
    # Generate per-sample seeds
    base_rng = np.random.default_rng(base_seed + split_hash % 1000000)
    per_sample_seeds = base_rng.integers(0, 2**31 - 1, size=n_samples, dtype=np.int64)
    
    # Create tasks
    tasks: List[Dict[str, Any]] = []
    for i_local in range(n_samples):
        flat_sample = {k: float(v[i_local]) for k, v in flat_params.items()}
        tasks.append({
            "out_dir": str(out_dir),
            "split": split_name,  # Format: "domain/train"
            "local_index": int(i_local),
            "seed": int(per_sample_seeds[i_local]),
            "image_spec": image_spec,
            "cfg": cfg,
            "params_cfg": params_cfg,
            "flat_sample": flat_sample,
            "meta": meta,
            "layer": layer,
            "save_maps": save_maps,
            "policy": policy,
            "tracks": tracks,
        })
    
    # Execute tasks
    label_file = split_name.replace("/", "_") + ".jsonl"
    if workers and int(workers) > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            it = ex.map(render_one_sample, tasks, chunksize=32)
            for label in tqdm(it, total=len(tasks), desc=f"generate:{split_name}", ncols=100):
                append_jsonl(out_dir / "labels" / label_file, label)
    else:
        for task in tqdm(tasks, desc=f"generate:{split_name}", ncols=100):
            label = render_one_sample(task)
            append_jsonl(out_dir / "labels" / label_file, label)
