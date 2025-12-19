#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baseline Runner Script

Runs a baseline method on a dataset and generates prediction files
compatible with the benchmark evaluation script.

Usage:
    python baselines/run_baseline.py --method radial_fit --dataset_dir out/dataset --output_dir preds/

Author: Anonymous
License: MIT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.radial_fit import RadialFitBaseline
from baselines.base import BaselineMethod, Prediction


def _iter_jsonl(path: Path):
    """Iterate over JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _get_method(name: str, **kwargs) -> BaselineMethod:
    """Factory function to create baseline method by name."""
    methods = {
        "radial_fit": RadialFitBaseline,
    }
    
    if name.lower() not in methods:
        raise ValueError(f"Unknown method: {name}. Available: {list(methods.keys())}")
    
    return methods[name.lower()](**kwargs)


def run_on_split(
    method: BaselineMethod,
    dataset_dir: Path,
    split: str,
    output_dir: Path,
    track: str = "image",
    labels_dir: Optional[Path] = None,
    protocol: Optional[str] = None,
    train_track: Optional[str] = None,
) -> List[Prediction]:
    """Run baseline method on a single split."""
    labels_path = (labels_dir if labels_dir is not None else (dataset_dir / "labels")) / f"{split}.jsonl"
    
    if not labels_path.exists():
        print(f"[Warning] Labels not found for split '{split}', skipping.")
        return []
    
    predictions = []
    
    for obj in tqdm(list(_iter_jsonl(labels_path)), desc=f"{method.name}:{split}"):
        sp = obj["sim_params"]
        
        # Load image (v3 paired: obj["images"][track]; legacy: obj["image"])
        tr = str(track).lower()
        if tr != "image":
            imgs = obj.get("images", {}) or {}
            img_rel = imgs.get(tr, obj.get("image", ""))
        else:
            img_rel = obj.get("image", "")
        img_path = dataset_dir / img_rel
        if not img_path.exists():
            print(f"[Warning] Image not found: {img_path}")
            continue
        
        image = np.array(Image.open(img_path))
        
        # Extract parameters needed for prediction
        pixel_size_m = float(sp.get("pixel_size_m", 1e-5))
        wavelength_m = float(sp.get("wavelength_m", 5.5e-7))
        refractive_index = float(sp.get("refractive_index", 1.0))
        index = int(obj["index"])
        
        # Run prediction
        pred = method.predict_single(
            image=image,
            pixel_size_m=pixel_size_m,
            wavelength_m=wavelength_m,
            refractive_index=refractive_index,
            index=index,
        )
        # Attach protocol metadata into prediction dict for downstream evaluation/reporting.
        # Note: BaselineMethod.Prediction is a dataclass, but we can inject extra fields by
        # overriding to_dict() at write time (see below).
        predictions.append(pred)
    
    # Save predictions
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"pred_{split}.jsonl"
    
    with output_path.open("w", encoding="utf-8") as f:
        for pred in predictions:
            d = pred.to_dict()
            d["split"] = str(split)
            d["input_track"] = str(track).lower()
            if protocol is not None:
                d["protocol"] = str(protocol)
            if train_track is not None:
                d["train_track"] = str(train_track).lower()
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    
    print(f"[{method.name}] Saved {len(predictions)} predictions to {output_path}")
    
    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Run baseline method on Newton's Rings dataset"
    )
    parser.add_argument(
        "--method", type=str, default="radial_fit",
        help="Baseline method name (default: radial_fit)"
    )
    parser.add_argument(
        "--dataset_dir", type=str, required=True,
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--output_dir", type=str, default="preds",
        help="Output directory for predictions"
    )
    parser.add_argument(
        "--splits", type=str, default="train,val,test",
        help="Comma-separated list of splits to process"
    )
    parser.add_argument(
        "--track", type=str, default="image",
        choices=["image", "srgb", "raw", "fft"],
        help="Which observation to run on: legacy image, v3 srgb, or v3 raw"
    )
    parser.add_argument(
        "--labels_dir", type=str, default=None,
        help="Optional labels directory (default: DATASET_DIR/labels). Useful for protocol views."
    )
    parser.add_argument(
        "--protocol", type=str, default=None,
        help="Optional protocol name to embed in prediction files (for reporting)."
    )
    parser.add_argument(
        "--train_track", type=str, default=None,
        choices=["image", "srgb", "raw", "fft"],
        help="Optional training track name to embed in prediction files (for cross-track reporting)."
    )
    
    # Method-specific parameters
    parser.add_argument("--r_min", type=int, default=12)
    parser.add_argument("--r_max", type=int, default=240)
    parser.add_argument("--k_fit", type=int, default=15)
    
    args = parser.parse_args()
    
    # Create method instance
    method = _get_method(
        args.method,
        r_min=args.r_min,
        r_max=args.r_max,
        k_fit=args.k_fit,
    )
    
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    labels_dir = Path(args.labels_dir) if args.labels_dir else None
    splits = [s.strip() for s in args.splits.split(",")]
    
    # Run on each split
    for split in splits:
        run_on_split(
            method,
            dataset_dir,
            split,
            output_dir,
            track=str(args.track),
            labels_dir=labels_dir,
            protocol=args.protocol,
            train_track=args.train_track,
        )
    
    print(f"\n[Done] Predictions saved to {output_dir}/")
    print(f"Run evaluation with:")
    print(f"  python benchmark/evaluate.py --dataset_dir {dataset_dir} --pred_dir {output_dir}")


if __name__ == "__main__":
    main()

