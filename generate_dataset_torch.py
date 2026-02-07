#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from newton_rings_torch.config_utils import dataset_tracks, load_yaml
from newton_rings_torch.dataset_generator_torch import generate_dataset_once_then_split_torch
from newton_rings_torch.io_utils import dump_yaml, ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Newton's Rings Dataset Generator (Torch backend)")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output directory from config")
    parser.add_argument("--num_train", type=int, default=None, help="Override dataset.num_train")
    parser.add_argument("--num_val", type=int, default=None, help="Override dataset.num_val")
    parser.add_argument("--num_test", type=int, default=None, help="Override dataset.num_test")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device (e.g., 'cpu', 'cuda', 'cuda:0', 'mps')")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"], help="Compute dtype")
    parser.add_argument("--micro_batch", type=int, default=1, help="Micro-batch size for GPU")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile JIT optimization")
    args = parser.parse_args()
    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg["output_dir"])
    ensure_dir(out_dir / "labels")
    cfg_resolved = copy.deepcopy(cfg)
    cfg_resolved["config_source"] = str(cfg_path).replace("\\", "/")
    dump_yaml(out_dir / "dataset_config_resolved.yaml", cfg_resolved)
    ds = cfg.get("dataset", {}) or {}
    if args.num_train is not None:
        ds["num_train"] = int(args.num_train)
    if args.num_val is not None:
        ds["num_val"] = int(args.num_val)
    if args.num_test is not None:
        ds["num_test"] = int(args.num_test)
    
    # Propagate overrides to all domains if present
    domains = ds.get("domains", None)
    if isinstance(domains, dict) and domains:
        for domain_name, domain_cfg in domains.items():
            if not isinstance(domain_cfg, dict): continue
            if args.num_train is not None:
                domain_cfg["train"] = int(args.num_train)
            if args.num_val is not None:
                domain_cfg["val"] = int(args.num_val)
            if args.num_test is not None:
                domain_cfg["test"] = int(args.num_test)
    ensure_dir(out_dir / "labels")
    generate_dataset_once_then_split_torch(cfg, out_dir, device=args.device, dtype=args.dtype, micro_batch=int(args.micro_batch), compile=args.compile)
    tracks = list(dataset_tracks(cfg))
    
    # Extract target range for manifest (Normalization parameters)
    target_param = "curvature_radius_m"
    params_cfg = cfg.get("params", {})
    target_cfg = params_cfg.get(target_param, {})
    if isinstance(target_cfg, dict) and "min" in target_cfg and "max" in target_cfg:
        target_range = [float(target_cfg["min"]), float(target_cfg["max"])]
    else:
        target_range = [0.2, 1.0] # Fallback to default
        
    domains_data = ds.get("domains", None)
    if isinstance(domains_data, dict) and domains_data:
        splits_manifest = {}
        for domain_name, domain_cfg in domains_data.items():
            if isinstance(domain_cfg, dict):
                for split_type in ["train", "val", "test"]:
                    count = domain_cfg.get(split_type, 0)
                    if count > 0:
                        split_name = f"{domain_name}/{split_type}"
                        splits_manifest[split_name] = int(count)
    else:
        named_splits = ds.get("named_splits", None)
        if isinstance(named_splits, dict) and named_splits:
            splits_manifest = {str(k): int(v) for k, v in named_splits.items()}
        else:
            splits_manifest = {"train": int(ds.get("num_train", 0)), "val": int(ds.get("num_val", 0)), "test": int(ds.get("num_test", 0))}
            
    manifest = {
        "output_dir": str(out_dir).replace("\\", "/"), 
        "tracks": tracks, 
        "splits": splits_manifest, 
        "version": "4.0-torch",
        "target_param": target_param,
        "target_range": target_range
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Torch dataset generated at: {out_dir}")


if __name__ == "__main__":
    main()
