#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Newton's Rings Dataset Generator - CLI Entry Point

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

# Add src/ to path for package imports without installation
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from newton_rings.config_utils import dataset_tracks, load_yaml
from newton_rings.dataset_generator import generate_dataset_once_then_split
from newton_rings.io_utils import dump_yaml, ensure_dir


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
    cfg = load_yaml(cfg_path)

    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg["output_dir"])
    ensure_dir(out_dir / "labels")

    # Save resolved configuration for reproducibility
    cfg_resolved = copy.deepcopy(cfg)
    cfg_resolved["config_source"] = str(cfg_path).replace("\\", "/")
    dump_yaml(out_dir / "dataset_config_resolved.yaml", cfg_resolved)

    # Get dataset config
    ds = cfg.get("dataset", {}) or {}

    # Apply command-line overrides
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
    tracks = list(dataset_tracks(cfg))
    
    # v4.0: Support domain structure
    domains = ds.get("domains", None)
    if isinstance(domains, dict) and domains:
        # New domain structure: build splits manifest from domains
        splits_manifest = {}
        for domain_name, domain_cfg in domains.items():
            if isinstance(domain_cfg, dict):
                for split_type in ["train", "val", "test"]:
                    count = domain_cfg.get(split_type, 0)
                    if count > 0:
                        split_name = f"{domain_name}/{split_type}"
                        splits_manifest[split_name] = int(count)
    else:
        # Legacy: named_splits or num_train/val/test
        named_splits = ds.get("named_splits", None)
        if isinstance(named_splits, dict) and named_splits:
            # Legacy v3 format
            splits_manifest = {str(k): int(v) for k, v in named_splits.items()}
        else:
            # Legacy simple format
            splits_manifest = {
                "train": int(ds.get("num_train", 0)),
                "val": int(ds.get("num_val", 0)),
                "test": int(ds.get("num_test", 0)),
            }
    
    manifest = {
        "output_dir": str(out_dir).replace("\\", "/"),
        "tracks": tracks,
        "splits": splits_manifest,
        "version": "4.0",  # Mark as v4.0 domain structure
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\n[Done] Dataset generated at: {out_dir}")


if __name__ == "__main__":
    main()
