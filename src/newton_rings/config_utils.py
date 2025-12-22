"""
Configuration utilities for Newton's Rings dataset generation.

Handles:
- YAML configuration loading
- Deep merging of configuration dicts
- Split policy resolution (IID/OOD)
- Per-split overrides for multi-domain benchmarks
- Dataset tracks detection

Author: Anonymous
License: MIT
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import yaml


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load and parse a YAML configuration file."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_cfg(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep merge override dict into base dict.
    
    Nested dictionaries are merged recursively.
    """
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_cfg(out[k], v)
        else:
            out[k] = v
    return out


def get_split_policy(cfg: Dict[str, Any], split: str) -> str:
    """
    Get the data distribution policy for a split.
    
    Supports multiple formats:
    - v4.0 domain structure: "domain/split_type" -> get from domains[domain].policy
    - v3 named_splits: dataset.split_policy dict
    - Legacy: dataset.split_policy: "iid" | "ood"
    
    Returns:
        "iid" or "ood"
    """
    ds = cfg.get("dataset", {}) or {}
    
    # v4.0: domain-based structure
    if "/" in split:
        domain_name = split.split("/", 1)[0]
        domains = ds.get("domains", {})
        if isinstance(domains, dict) and domain_name in domains:
            domain_cfg = domains[domain_name]
            if isinstance(domain_cfg, dict) and "policy" in domain_cfg:
                return str(domain_cfg["policy"]).lower()
    
    # Legacy: split_policy dict or string
    pol = ds.get("split_policy", "iid")
    if isinstance(pol, dict):
        return str(pol.get(split, pol.get("default", "iid"))).lower()
    return str(pol).lower()


def get_split_overrides(cfg: Dict[str, Any], split: str) -> Dict[str, Any]:
    """
    Get domain-specific overrides for a split (v4.0+).
    
    Supports:
    - v4.0: domain_overrides[domain_name] for "domain/split_type" format
    - v3: split_overrides[split_name] for legacy format
    
    Format:
      dataset:
        domain_overrides:  # v4.0
          wavelength_blue:
            light: {...}
        split_overrides:  # v3 legacy
          test_ood_light:
            light: {...}
    """
    ds = cfg.get("dataset", {}) or {}
    
    # v4.0: Extract domain name from "domain/split_type"
    if "/" in split:
        domain_name = split.split("/", 1)[0]
        domain_overrides = ds.get("domain_overrides", {}) or {}
        if isinstance(domain_overrides, dict) and domain_name in domain_overrides:
            ov = domain_overrides[domain_name]
            return ov if isinstance(ov, dict) else {}
    
    # v3 legacy: split_overrides
    so = ds.get("split_overrides", {}) or {}
    if not isinstance(so, dict):
        return {}
    ov = so.get(split, {}) or {}
    return ov if isinstance(ov, dict) else {}


def effective_params_cfg(cfg: Dict[str, Any], split: str) -> Dict[str, Any]:
    """
    Get effective parameter configuration for a split.
    
    For OOD splits, merges ood_overrides into base params.
    """
    base_params = cfg.get("params", {}) or {}
    if get_split_policy(cfg, split) == "ood":
        out = merge_cfg(base_params, cfg.get("ood_overrides", {}) or {})
    else:
        out = base_params
    # v3 per-split params overrides
    ov = get_split_overrides(cfg, split)
    if isinstance(ov.get("params", None), dict):
        out = merge_cfg(out, ov.get("params", {}) or {})
    return out


def effective_camera_cfg(cfg: Dict[str, Any], split: str) -> Dict[str, Any]:
    """
    Get effective camera configuration for a split.

    For OOD splits, merges ood_camera_overrides into base camera config.
    """
    base_cam = cfg.get("camera", {}) or {}
    if get_split_policy(cfg, split) == "ood":
        out = merge_cfg(base_cam, cfg.get("ood_camera_overrides", {}) or {})
    else:
        out = base_cam
    ov = get_split_overrides(cfg, split)
    if isinstance(ov.get("camera", None), dict):
        out = merge_cfg(out, ov.get("camera", {}) or {})
    return out


def effective_light_cfg(cfg: Dict[str, Any], split: str) -> Dict[str, Any]:
    """
    Get effective light configuration for a split.

    For OOD splits, merges ood_light_overrides into base light config.
    """
    base_light = cfg.get("light", {}) or {}
    if get_split_policy(cfg, split) == "ood":
        out = merge_cfg(base_light, cfg.get("ood_light_overrides", {}) or {})
    else:
        out = base_light
    ov = get_split_overrides(cfg, split)
    if isinstance(ov.get("light", None), dict):
        out = merge_cfg(out, ov.get("light", {}) or {})
    return out


def effective_optics_cfg(cfg: Dict[str, Any], split: str) -> Dict[str, Any]:
    """
    Get effective optics configuration for a split.

    For OOD splits, merges ood_optics_overrides into base optics config.
    """
    base_optics = cfg.get("optics", {}) or {}
    if get_split_policy(cfg, split) == "ood":
        out = merge_cfg(base_optics, cfg.get("ood_optics_overrides", {}) or {})
    else:
        out = base_optics
    ov = get_split_overrides(cfg, split)
    if isinstance(ov.get("optics", None), dict):
        out = merge_cfg(out, ov.get("optics", {}) or {})
    return out


def group_splits_by_policy(cfg: Dict[str, Any], splits: Iterable[str]) -> Dict[str, List[str]]:
    """
    Group splits by their distribution policy.
    
    Returns:
        Dict mapping policy ("iid"/"ood") to list of splits
        e.g., {"iid": ["train"], "ood": ["val", "test"]}
    """
    out: Dict[str, List[str]] = {}
    for sp in splits:
        pol = get_split_policy(cfg, sp)
        out.setdefault(pol, []).append(sp)
    return out


def dataset_tracks(cfg: Dict[str, Any]) -> Tuple[str, ...]:
    """
    Determine dataset output tracks.

    v1/v2 default: ("srgb",) where 'srgb' maps to legacy single PNG output.
    v3: ("raw","srgb") to output paired observations.
    """
    ds = cfg.get("dataset", {}) or {}
    tr = ds.get("tracks", None)
    if tr is None:
        # Backward default: legacy images/ directory
        return ("srgb",)
    if isinstance(tr, str):
        tr = [tr]
    out = tuple(str(x).lower() for x in (tr or []))
    if not out:
        return ("srgb",)
    return out


def unflatten(flat: Dict[str, float]) -> Dict[str, Any]:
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
