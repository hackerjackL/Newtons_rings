#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baseline runner (single-method) — kept for backwards compatibility.

For the new scalable "methods-as-probes" workflow, prefer:
  python tools/run_probes.py ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
from PIL import Image
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):  # type: ignore
        return x

# Ensure project root import works when executed as a script
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.base import BaselineMethod, Prediction
from baselines.radial_fit import RadialFitBaseline
from baselines.hough_circles import HoughCirclesBaseline
from baselines.fft_analysis import FFTAnalysisBaseline
from baselines.least_squares_fit import LeastSquaresFitBaseline


def _iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _get_method(name: str, **kwargs) -> BaselineMethod:
    name = str(name).lower().strip()
    if name == "radial_fit":
        return RadialFitBaseline(**kwargs)
    elif name == "hough_circles":
        return HoughCirclesBaseline(**kwargs)
    elif name == "fft_analysis":
        return FFTAnalysisBaseline(**kwargs)
    elif name == "least_squares_fit":
        return LeastSquaresFitBaseline(**kwargs)
    raise ValueError(f"Unknown method: {name}")


def _pick_image_rel(obj: Dict, track: str) -> str:
    tr = str(track).lower()
    if tr == "image":
        return str(obj.get("image", ""))
    imgs = obj.get("images", {}) or {}
    if isinstance(imgs, dict) and tr in imgs and imgs[tr]:
        return str(imgs[tr])
    return str(obj.get("image", ""))


def run_on_split(
    method: BaselineMethod,
    dataset_dir: Path,
    split: str,
    output_dir: Path,
    *,
    track: str = "image",
    labels_dir: Optional[Path] = None,
    protocol: Optional[str] = None,
    train_track: Optional[str] = None,
) -> List[Prediction]:
    labels_root = labels_dir if labels_dir is not None else (dataset_dir / "labels")
    labels_path = labels_root / f"{split}.jsonl"
    if not labels_path.exists():
        print(f"[Warning] Labels not found for split '{split}', skipping.")
        return []

    preds: List[Prediction] = []
    for obj in tqdm(list(_iter_jsonl(labels_path)), desc=f"{method.name}:{split}"):
        sp = obj["sim_params"]
        img_rel = _pick_image_rel(obj, track=track)
        img_path = dataset_dir / img_rel
        if not img_path.exists():
            continue
        image = np.array(Image.open(img_path))

        pixel_size_m = float(sp.get("pixel_size_m", 1e-5))
        wavelength_m = float(sp.get("wavelength_m", 5.5e-7))
        refractive_index = float(sp.get("refractive_index", 1.0))
        idx = int(obj["index"])

        pred = method.predict_single(
            image=image,
            pixel_size_m=pixel_size_m,
            wavelength_m=wavelength_m,
            refractive_index=refractive_index,
            index=idx,
        )
        preds.append(pred)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"pred_{split}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for p in preds:
            d = p.to_dict()
            d["split"] = str(split)
            d["input_track"] = str(track).lower()
            if protocol is not None:
                d["protocol"] = str(protocol)
            if train_track is not None:
                d["train_track"] = str(train_track).lower()
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"[{method.name}] Saved {len(preds)} predictions to {out_path}")
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a baseline method on Newton's Rings dataset.")
    ap.add_argument("--method", type=str, default="radial_fit")
    ap.add_argument("--dataset_dir", type=str, required=True)
    ap.add_argument("--output_dir", type=str, default="preds")
    ap.add_argument("--splits", type=str, default="train,val,test")
    ap.add_argument("--track", type=str, default="image", choices=["image", "srgb", "raw", "fft"])
    ap.add_argument("--labels_dir", type=str, default=None)
    ap.add_argument("--protocol", type=str, default=None)
    ap.add_argument("--train_track", type=str, default=None, choices=["image", "srgb", "raw", "fft"])

    # method params
    ap.add_argument("--r_min", type=int, default=12)
    ap.add_argument("--r_max", type=int, default=240)
    ap.add_argument("--k_fit", type=int, default=15)
    ap.add_argument("--no_center_search", action="store_true")

    args = ap.parse_args()
    method = _get_method(
        args.method,
        r_min=int(args.r_min),
        r_max=int(args.r_max),
        k_fit=int(args.k_fit),
        center_search=not bool(args.no_center_search),
    )

    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    labels_dir = Path(args.labels_dir) if args.labels_dir else None
    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]

    for sp in splits:
        run_on_split(
            method,
            dataset_dir,
            sp,
            out_dir,
            track=str(args.track),
            labels_dir=labels_dir,
            protocol=args.protocol,
            train_track=args.train_track,
        )

    print(f"\n[Done] Predictions saved to {out_dir}/")


if __name__ == "__main__":
    main()


