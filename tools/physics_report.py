#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Physics verification report generator (post-process).

Reads JSONL outputs produced by verify_physics.py (mode=image/analytic) and generates:
- A global CSV summary table across datasets/splits (used/total, fail_rate, p50/p95/max, etc.)
- Per-dataset per-split Top-K outlier lists (by R_rel_err desc)
- Montage images (3x3 no-gap grids) for:
  - worst N samples (largest R_rel_err)
  - best  N samples (smallest R_rel_err, optionally filtered by r2)

This tool does NOT re-run simulation data; it only analyzes existing verification JSONL outputs.

Typical usage (Linux):
  python tools/physics_report.py \
    --datasets out/big_vis512_real_lambda_20k out/big_vis512_narrow_20k out/big_vis512_mono_20k out/big_vis512_white_20k out/big_vis512_ood_20k \
    --splits train val test \
    --mode image \
    --result_dir result/physics_report
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _as_posix(p: Path) -> str:
    return str(p).replace("\\", "/")


def _q(arr: np.ndarray, q: float) -> Optional[float]:
    if arr.size == 0:
        return None
    return float(np.quantile(arr, q))


def _fmt(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return f"{x:.10g}"


@dataclass(frozen=True)
class ItemRec:
    dataset: str
    domain: Optional[str]
    split: str
    index: int
    image_rel: str
    image_abs: Optional[str]
    r2: Optional[float]
    R_rel_err: Optional[float]
    num_rings_detected: Optional[int]


def _resolve_image_path(dataset_dir: Path, rec: Dict[str, Any]) -> Optional[Path]:
    # Prefer recorded absolute path if present
    p_abs = rec.get("image_abs")
    if isinstance(p_abs, str) and p_abs:
        p = Path(p_abs)
        if p.exists():
            return p
    # Fall back to dataset_dir + relative path
    p_rel = rec.get("image")
    if isinstance(p_rel, str) and p_rel:
        p = (dataset_dir / p_rel).resolve()
        if p.exists():
            return p
    return None


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    _ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _make_grid_no_gap(
    image_paths: Sequence[Path],
    out_path: Path,
    grid_hw: Tuple[int, int] = (3, 3),
    resize_hw: Optional[Tuple[int, int]] = None,
) -> None:
    """Create a fixed-size no-gap grid montage.

    Keeps RGB images in color; keeps grayscale as single channel.
    """
    gh, gw = grid_hw
    assert gh > 0 and gw > 0
    if len(image_paths) == 0:
        return

    imgs: List[Image.Image] = []
    for p in image_paths:
        im = Image.open(p)
        # Preserve RGB when available; otherwise use L
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("L")
        else:
            im = im.convert("RGB")
        imgs.append(im)

    if resize_hw is None:
        # Use the first image size as tile size
        tile_w, tile_h = imgs[0].size
    else:
        tile_h, tile_w = resize_hw

    canvas_mode = "RGB" if imgs[0].mode == "RGB" else "L"
    canvas = Image.new(canvas_mode, (tile_w * gw, tile_h * gh))

    for i in range(min(len(imgs), gh * gw)):
        r = i // gw
        c = i % gw
        im = imgs[i]
        if im.size != (tile_w, tile_h):
            im = im.resize((tile_w, tile_h), resample=Image.BILINEAR)
        canvas.paste(im, (c * tile_w, r * tile_h))

    _ensure_dir(out_path.parent)
    canvas.save(out_path)


def _process_split(
    dataset_dir: Path,
    dataset_name: str,
    domain: Optional[str],
    split: str,
    jsonl_path: Path,
    args: argparse.Namespace,
    result_dir: Path,
    summary_rows: List[Dict[str, Any]],
    r2_thresholds: List[float],
    rerr_thresholds: List[float],
    track: Optional[str] = None,
) -> None:
    """Process a single split (domain+split for v4.0, or just split for v3)."""
    items: List[Dict[str, Any]] = []
    summary_obj: Optional[Dict[str, Any]] = None
    for o in _iter_jsonl(jsonl_path):
        if o.get("type") == "item":
            items.append(o)
        elif o.get("type") == "summary":
            summary_obj = o

    total_scanned = int(summary_obj.get("total_scanned")) if summary_obj and summary_obj.get("total_scanned") is not None else len(items)
    used = int(summary_obj.get("used")) if summary_obj and summary_obj.get("used") is not None else len(items)
    fail_rate = (float((total_scanned - used) / total_scanned) if total_scanned > 0 else None)

    r2 = np.array([x["r2"] for x in items if x.get("r2") is not None], dtype=np.float64)
    err = np.array([x["R_rel_err"] for x in items if x.get("R_rel_err") is not None], dtype=np.float64)

    split_display = f"{domain}_{split}" if domain else split
    if track:
        split_display = f"{split_display}_{track}"
    
    row: Dict[str, Any] = {
        "dataset": _as_posix(dataset_dir),
        "dataset_name": dataset_name,
        "domain": domain or "",
        "split": split,
        "track": track or "",
        "split_display": split_display,
        "mode": args.mode,
        "jsonl": _as_posix(jsonl_path),
        "total": total_scanned,
        "used": used,
        "fail_rate": _fmt(fail_rate),
        "Rerr_p50": _fmt(_q(err, 0.50)),
        "Rerr_p95": _fmt(_q(err, 0.95)),
        "Rerr_max": _fmt(float(err.max()) if err.size else None),
        "r2_p50": _fmt(_q(r2, 0.50)),
        "r2_p95": _fmt(_q(r2, 0.95)),
        "r2_min": _fmt(float(r2.min()) if r2.size else None),
    }

    # rates
    for t in rerr_thresholds:
        key = f"Rerr_ge_{int(round(t*100))}pct_rate"
        row[key] = _fmt(float(np.mean(err >= t)) if err.size else None)
    for t in r2_thresholds:
        key = f"r2_lt_{t}_rate"
        row[key] = _fmt(float(np.mean(r2 < t)) if r2.size else None)

    summary_rows.append(row)

    # Build ItemRec list for ordering
    recs: List[ItemRec] = []
    for it in items:
        recs.append(
            ItemRec(
                dataset=_as_posix(dataset_dir),
                domain=domain,
                split=split,
                index=int(it.get("index", -1)),
                image_rel=str(it.get("image", "")),
                image_abs=it.get("image_abs"),
                r2=(float(it["r2"]) if it.get("r2") is not None else None),
                R_rel_err=(float(it["R_rel_err"]) if it.get("R_rel_err") is not None else None),
                num_rings_detected=(int(it["num_rings_detected"]) if it.get("num_rings_detected") is not None else None),
            )
        )

    # Outlier Top-K list (by error desc)
    out_dir = result_dir / dataset_name / split_display
    _ensure_dir(out_dir)

    outliers = [r for r in recs if r.R_rel_err is not None]
    outliers.sort(key=lambda x: float(x.R_rel_err), reverse=True)
    topk = outliers[: int(args.topk)]

    outlier_csv = out_dir / f"outliers_top{int(args.topk)}_{args.mode}.csv"
    _write_csv(
        outlier_csv,
        fieldnames=[
            "dataset",
            "domain",
            "split",
            "index",
            "R_rel_err",
            "r2",
            "num_rings_detected",
            "image_rel",
            "image_abs",
        ],
        rows=[
            {
                "dataset": r.dataset,
                "domain": r.domain or "",
                "split": r.split,
                "index": r.index,
                "R_rel_err": _fmt(r.R_rel_err),
                "r2": _fmt(r.r2),
                "num_rings_detected": ("" if r.num_rings_detected is None else r.num_rings_detected),
                "image_rel": r.image_rel,
                "image_abs": (r.image_abs or ""),
            }
            for r in topk
        ],
    )

    # Best-N list (by error asc), prefer high-r2 if possible
    montage_n = int(args.montage_n)
    best = [
        r for r in recs
        if r.R_rel_err is not None and r.r2 is not None and r.r2 >= float(args.good_r2_min)
    ]
    best.sort(key=lambda x: float(x.R_rel_err))
    if len(best) < montage_n:
        # fallback: ignore r2 constraint but still pick smallest errors
        best = [r for r in recs if r.R_rel_err is not None]
        best.sort(key=lambda x: float(x.R_rel_err))
    best_n = best[:montage_n]

    worst = outliers[:montage_n]

    # Create montages (36 => 4 grids)
    def build_montages(which: str, chosen: List[ItemRec]) -> None:
        # Resolve paths and keep existing images only
        img_paths: List[Path] = []
        kept: List[ItemRec] = []
        for r in chosen:
            p = _resolve_image_path(dataset_dir, {
                "image": r.image_rel,
                "image_abs": r.image_abs,
            })
            if p is None:
                continue
            img_paths.append(p)
            kept.append(r)

        # Save the selected list
        sel_csv = out_dir / f"{which}_selected_{args.mode}.csv"
        _write_csv(
            sel_csv,
            fieldnames=[
                "dataset",
                "domain",
                "split",
                "index",
                "R_rel_err",
                "r2",
                "num_rings_detected",
                "image_rel",
                "image_abs",
                "image_path",
            ],
            rows=[
                {
                    "dataset": r.dataset,
                    "domain": r.domain or "",
                    "split": r.split,
                    "index": r.index,
                    "R_rel_err": _fmt(r.R_rel_err),
                    "r2": _fmt(r.r2),
                    "num_rings_detected": ("" if r.num_rings_detected is None else r.num_rings_detected),
                    "image_rel": r.image_rel,
                    "image_abs": (r.image_abs or ""),
                    "image_path": _as_posix(img_paths[i]),
                }
                for i, r in enumerate(kept)
            ],
        )

        # Create montage grids
        per_grid = 9
        # Force exactly montage_n samples if possible; montage_n should be multiple of 9 for clean grids.
        img_paths = img_paths[:montage_n]
        n_grids = int(np.ceil(len(img_paths) / per_grid)) if len(img_paths) else 0
        for gi in range(n_grids):
            chunk = img_paths[gi * per_grid : (gi + 1) * per_grid]
            if not chunk:
                continue
            out_img = out_dir / f"montage_{which}_{args.mode}_{gi+1:02d}.png"
            _make_grid_no_gap(chunk, out_img, grid_hw=(3, 3), resize_hw=None)

    build_montages("worst", worst)
    build_montages("best", best_n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate physics verification summary/outlier reports.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Dataset directories (each contains labels/ and images/).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to process (default: train val test).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="image",
        choices=["image", "analytic"],
        help="Which verify_physics mode JSONL to read (default: image).",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default="result/physics_report",
        help="Output directory for CSVs and montages (default: result/physics_report).",
    )
    parser.add_argument("--topk", type=int, default=50, help="Top-K outliers to export (default: 50).")
    parser.add_argument(
        "--montage_n",
        type=int,
        default=36,
        help="How many worst/best samples to montage per split (default: 36 => 4 grids).",
    )
    parser.add_argument(
        "--good_r2_min",
        type=float,
        default=0.999,
        help="Minimum r2 to consider a sample 'good' (default: 0.999).",
    )
    parser.add_argument(
        "--r2_thresholds",
        type=str,
        default="0.995,0.99,0.98,0.95",
        help="Comma-separated r2 thresholds for low-confidence rates.",
    )
    parser.add_argument(
        "--rerr_thresholds",
        type=str,
        default="0.05,0.10,0.20,0.50,1.00",
        help="Comma-separated R_rel_err thresholds for outlier rates.",
    )
    args = parser.parse_args()

    r2_thresholds = [float(x) for x in str(args.r2_thresholds).split(",") if x.strip()]
    rerr_thresholds = [float(x) for x in str(args.rerr_thresholds).split(",") if x.strip()]

    result_dir = Path(args.result_dir)
    _ensure_dir(result_dir)

    summary_rows: List[Dict[str, Any]] = []

    for ds in args.datasets:
        dataset_dir = Path(ds)
        dataset_name = dataset_dir.name

        # v4.0-aware: Check for domain-based structure first
        verify_physics_dir = dataset_dir / "verify_physics"
        domain_based = False
        domain_splits: List[Tuple[str, str]] = []  # List of (domain, split) tuples
        
        if verify_physics_dir.exists():
            # Check if it's domain-based structure (v4.0)
            # Look for files like {domain}_{split}/physics_verify_*.jsonl
            for subdir in verify_physics_dir.iterdir():
                if subdir.is_dir():
                    # Try to parse {domain}_{split} format (domain may contain underscores)
                    parts = subdir.name.rsplit("_", 1)
                    if len(parts) == 2:
                        domain, split = parts
                        if split in args.splits:
                            domain_based = True
                            domain_splits.append((domain, split))
        
        if domain_based:
            # v4.0 domain-based structure - process available tracks (raw, srgb)
            for domain, split in domain_splits:
                tracks = ["srgb", "raw"]
                for track in tracks:
                    jsonl_path = verify_physics_dir / f"{domain}_{split}" / f"physics_verify_{args.mode}_{track}.jsonl"
                    if jsonl_path.exists():
                        # Process this domain+split+track combination
                        _process_split(dataset_dir, dataset_name, domain, split, jsonl_path, args, result_dir, summary_rows, r2_thresholds, rerr_thresholds, track=track)
        else:
            # v3 or legacy structure - process available tracks
            for split in args.splits:
                tracks = ["srgb", "raw", "image"]
                for track in tracks:
                    if track == "image":
                        # Legacy format
                        jsonl_path = dataset_dir / "images" / split / f"physics_verify_{args.mode}.jsonl"
                    else:
                        jsonl_path = dataset_dir / "verify_physics" / split / f"physics_verify_{args.mode}_{track}.jsonl"
                    
                    if jsonl_path.exists():
                        # Process this split+track combination
                        _process_split(dataset_dir, dataset_name, None, split, jsonl_path, args, result_dir, summary_rows, r2_thresholds, rerr_thresholds, track=track)

    # Global summary CSV
    if summary_rows:
        # stable header
        base_cols = [
            "dataset",
            "dataset_name",
            "domain",
            "split",
            "track",
            "split_display",
            "mode",
            "jsonl",
            "total",
            "used",
            "fail_rate",
            "Rerr_p50",
            "Rerr_p95",
            "Rerr_max",
            "r2_p50",
            "r2_p95",
            "r2_min",
        ]
        rate_cols = [f"Rerr_ge_{int(round(t*100))}pct_rate" for t in rerr_thresholds] + [f"r2_lt_{t}_rate" for t in r2_thresholds]
        cols = base_cols + rate_cols
        out_csv = result_dir / f"summary_{args.mode}.csv"
        _write_csv(out_csv, cols, summary_rows)
        print(f"[Saved] summary CSV -> {_as_posix(out_csv)}")
    else:
        print("[Warning] No rows generated. Did you run verify_physics.py with JSONL saving enabled?")


if __name__ == "__main__":
    main()

