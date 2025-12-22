#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Physics Consistency Verification Script

Verifies that generated Newton's rings images follow the expected physical model:
    r² = (m × λ × R) / n

Two verification modes:
1. Analytic (self-proving): Uses ground truth labels to verify internal consistency
2. Image-based (non-self-proving): Detects rings from rendered images and
   re-estimates curvature radius R, comparing to ground truth

The image-based mode is crucial for validating simulation correctness without
circular reasoning (essential for top-tier publications).

Usage:
    python verify_physics.py --labels out/dataset/labels/train.jsonl --mode image
    python verify_physics.py --labels out/dataset/labels/train.jsonl --mode analytic

Author: Anonymous
License: MIT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def _append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _overwrite_jsonl(path: Path, objs: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in objs:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _iter_jsonl(path: Path):
    """Iterate over lines in a JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _fit_r2_m(rings: List[Dict]) -> Tuple[float, float]:
    """
    Fit r² vs. m from ground truth ring radii.
    
    Model: r² = slope × m + intercept
    
    Args:
        rings: List of dicts with 'm' and 'r_px' keys
    
    Returns:
        slope: Fitted slope (r²/m in px²)
        r2_score: Coefficient of determination
    """
    m = np.array([int(x["m"]) for x in rings], dtype=np.float64)
    r = np.array([float(x["r_px"]) for x in rings], dtype=np.float64)
    y = r * r
    
    A = np.vstack([m, np.ones_like(m)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    
    y_hat = slope * m + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2) + 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    
    return float(slope), float(r2)


def _fit_r2_k(r_px: np.ndarray) -> Tuple[float, float]:
    """
    Fit r² vs. k from detected ring radii.
    
    Uses detected ring indices k = 1, 2, ..., K (not physical order m).
    The slope is independent of phase offset, enabling R estimation.
    
    Args:
        r_px: Array of detected ring radii in pixels
    
    Returns:
        slope: Fitted slope (r²/k in px²)
        r2_score: Coefficient of determination
    """
    k = np.arange(1, len(r_px) + 1, dtype=np.float64)
    y = (r_px.astype(np.float64) ** 2)
    
    A = np.vstack([k, np.ones_like(k)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    
    y_hat = slope * k + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2) + 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    
    return float(slope), float(r2)


def _radial_profile(
    img01: np.ndarray,
    cx: float,
    cy: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute azimuthal average (radial profile) of an image.
    
    Args:
        img01: Normalized image [0, 1]
        cx, cy: Center coordinates in pixels
    
    Returns:
        r_px: Radial indices (0 to max_r)
        prof: Average intensity at each radius
    """
    h, w = img01.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    bin_idx = rr.astype(np.int32).ravel()

    # Maximum radius: minimum distance to image edge
    max_r = int(min(cx, cy, (w - 1) - cx, (h - 1) - cy))
    max_r = max(1, max_r)
    valid = bin_idx <= max_r
    bin_idx = bin_idx[valid]

    vals = img01.ravel()[valid]
    s = np.bincount(bin_idx, weights=vals, minlength=max_r + 1)
    c = np.bincount(bin_idx, minlength=max_r + 1)
    prof = s / np.maximum(c, 1)
    r_px = np.arange(len(prof), dtype=np.int32)
    
    return r_px, prof.astype(np.float64)


def _detect_ring_radii_from_image(
    img_uint: np.ndarray,
    cx: float,
    cy: float,
    r_min: int,
    r_max: int,
    smooth_sigma: float,
    bg_sigma: float,
    prominence: float,
    peak_distance: int,
) -> np.ndarray:
    """
    Detect ring radii from a Newton's rings image.
    
    Pipeline:
    1. Compute radial average profile
    2. Remove low-frequency background (illumination/vignetting)
    3. Smooth to reduce noise
    4. Find peaks/valleys (dark fringes = minima in profile)
    
    Args:
        img_uint: Input image (uint8 or uint16)
        cx, cy: Ring center coordinates
        r_min, r_max: Radial search range in pixels
        smooth_sigma: Gaussian smoothing sigma for profile
        bg_sigma: Background estimation sigma
        prominence: Peak detection prominence (0 = adaptive)
        peak_distance: Minimum distance between detected peaks
    
    Returns:
        Array of detected ring radii in pixels
    """
    # Normalize image (support grayscale/Bayer mosaic or RGB)
    if img_uint.ndim == 3 and img_uint.shape[2] == 3:
        if img_uint.dtype == np.uint16:
            rgb01 = img_uint.astype(np.float64) / 65535.0
        else:
            rgb01 = img_uint.astype(np.float64) / 255.0
        img01 = 0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]
    else:
        if img_uint.dtype == np.uint16:
            img01 = img_uint.astype(np.float64) / 65535.0
        else:
            img01 = img_uint.astype(np.float64) / 255.0

    # RAW mosaic often benefits from a tiny pre-blur to suppress CFA sampling artifacts
    # (does not change physics, only stabilizes peak detection).
    if img_uint.ndim == 2 and img_uint.dtype == np.uint16:
        img01 = gaussian_filter1d(img01, sigma=0.7, mode="nearest")

    r_px, prof = _radial_profile(img01, cx=cx, cy=cy)
    r_max = min(int(r_max), int(r_px[-1]))
    r_min = max(0, int(r_min))
    
    if r_max <= r_min + 5:
        return np.array([], dtype=np.float64)

    prof_roi = prof[: r_max + 1]
    
    # Background subtraction (remove illumination gradient)
    bg = gaussian_filter1d(prof_roi, sigma=float(bg_sigma), mode="nearest")
    d = prof_roi - bg
    d = gaussian_filter1d(d, sigma=float(smooth_sigma), mode="nearest")

    # Extract ROI for peak detection
    roi = d[r_min : r_max + 1]
    
    # Adaptive prominence for low-contrast images (e.g., white light)
    # Slightly more forgiving adaptive prominence for low-contrast / RAW-like inputs
    prom = float(prominence) if prominence > 0 else float(max(0.0015, 0.35 * np.std(roi)))
    dist = int(max(1, peak_distance))
    
    # Detect both minima (dark fringes) and maxima (bright fringes)
    # Use whichever yields more detections for robustness
    peaks_min, _ = find_peaks(-roi, prominence=prom, distance=dist)
    peaks_max, _ = find_peaks(roi, prominence=prom, distance=dist)
    peaks = peaks_min if len(peaks_min) >= len(peaks_max) else peaks_max
    
    if len(peaks) == 0:
        return np.array([], dtype=np.float64)

    radii = peaks.astype(np.float64) + float(r_min)
    return radii


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Physics Consistency Verification for Newton's Rings"
    )
    parser.add_argument(
        "--labels", type=str, required=True,
        help="Path to labels JSONL file"
    )
    parser.add_argument(
        "--mode", type=str, default="image",
        choices=["image", "analytic"],
        help="Verification mode: 'image' (non-self-proving) or 'analytic' (self-proving)"
    )
    parser.add_argument(
        "--track", type=str, default="srgb",
        choices=["srgb", "raw", "image"],
        help=(
            "Which observation to verify in image mode. "
            "'srgb' uses images_srgb, 'raw' uses images_raw, "
            "'image' uses legacy obj['image']."
        ),
    )
    parser.add_argument(
        "--output_jsonl", type=str, default=None,
        help=(
            "Optional path to save per-sample verification results as JSONL. "
            "If not set, defaults to DATASET_DIR/images/<split>/physics_verify_<mode>.jsonl"
        )
    )
    parser.add_argument(
        "--no_save_jsonl", action="store_true",
        help="Disable saving JSONL results (default is to save)."
    )
    parser.add_argument(
        "--append_jsonl", action="store_true",
        help="Append to output JSONL instead of overwriting (default: overwrite)."
    )
    parser.add_argument(
        "--max_items", type=int, default=500,
        help="Maximum number of samples to verify (for speed)"
    )
    parser.add_argument(
        "--m_max", type=int, default=30,
        help="Maximum ring order to use in analytic mode"
    )
    parser.add_argument(
        "--r_min", type=int, default=12,
        help="Minimum radius for ring detection (pixels)"
    )
    parser.add_argument(
        "--r_max", type=int, default=250,
        help="Maximum radius for ring detection (pixels)"
    )
    parser.add_argument(
        "--smooth_sigma", type=float, default=1.5,
        help="Radial profile smoothing sigma (pixels)"
    )
    parser.add_argument(
        "--bg_sigma", type=float, default=35.0,
        help="Background removal sigma (pixels)"
    )
    parser.add_argument(
        "--prominence", type=float, default=0.0,
        help="Peak detection prominence (0 = adaptive)"
    )
    parser.add_argument(
        "--peak_distance", type=int, default=3,
        help="Minimum distance between peaks (pixels)"
    )
    parser.add_argument(
        "--k_fit", type=int, default=20,
        help="Number of detected rings to use for R estimation"
    )
    args = parser.parse_args()

    labels_path = Path(args.labels)
    # v4.0-aware: Parse domain and split from filename (e.g., "iid_train.jsonl" -> domain="iid", split="train")
    # v3 format: "train.jsonl" -> domain=None, split="train"
    filename_stem = labels_path.stem
    parts = filename_stem.split("_", 1)
    if len(parts) == 2:
        domain, split = parts
    else:
        domain, split = None, filename_stem
    
    items = []
    for i, obj in enumerate(_iter_jsonl(labels_path)):
        items.append(obj)
        if len(items) >= int(args.max_items):
            break

    if not items:
        raise SystemExit("Labels file is empty.")

    r2_list = []
    rel_err_list = []
    ring_count_list = []
    per_item_records: List[Dict[str, Any]] = []
    dataset_root = labels_path.parent.parent

    save_jsonl = not bool(args.no_save_jsonl)
    output_jsonl: Optional[Path]
    result_jsonl: Optional[Path] = None
    if args.output_jsonl:
        output_jsonl = Path(args.output_jsonl)
    else:
        # v4.0-aware: Use domain_split format for output directory
        tr = str(args.track).lower()
        if domain:
            # v4.0 domain-based structure: verify_physics/{domain}_{split}/
            output_jsonl = dataset_root / "verify_physics" / f"{domain}_{split}" / f"physics_verify_{args.mode}_{tr}.jsonl"
            result_dir = Path("result") / "physics_verify" / dataset_root.name / f"{domain}_{split}"
        else:
            # v3 structure: verify_physics/{split}/
            output_jsonl = dataset_root / "verify_physics" / split / f"physics_verify_{args.mode}_{tr}.jsonl"
            result_dir = Path("result") / "physics_verify" / dataset_root.name / split
        
        result_jsonl = result_dir / f"physics_verify_{args.mode}_{tr}.jsonl"

    for obj in items:
        sp = obj["sim_params"]
        lam = float(sp["wavelength_m"])
        R_true = float(sp["curvature_radius_m"])
        n = float(sp["refractive_index"])
        pixel_size_m = float(sp.get("pixel_size_m", np.nan))

        img_path: Optional[Path] = None
        num_rings_detected: Optional[int] = None

        if args.mode == "analytic":
            # Use ground truth ring radii from labels
            rr = obj["ring_radii_px"]
            rings = rr["rings"][: int(args.m_max)]
            slope_px2, r2 = _fit_r2_m(rings)
        else:
            # Detect rings from rendered image
            if str(args.track).lower() == "image":
                img_rel = Path(obj["image"])
            else:
                imgs = obj.get("images", {}) or {}
                img_rel = Path(imgs.get(str(args.track).lower(), obj.get("image", "")))
            img_path = (dataset_root / img_rel).resolve()
            
            if not img_path.exists():
                print(f"[Warning] Image not found: {img_path}", file=sys.stderr)
                continue

            img = np.array(Image.open(img_path))
            h, w = img.shape[:2]
            cx = (w - 1) / 2.0 + float(sp.get("center_dx_px", 0.0))
            cy = (h - 1) / 2.0 + float(sp.get("center_dy_px", 0.0))

            radii = _detect_ring_radii_from_image(
                img_uint=img,
                cx=cx,
                cy=cy,
                r_min=int(args.r_min),
                r_max=int(args.r_max),
                smooth_sigma=float(args.smooth_sigma),
                bg_sigma=float(args.bg_sigma),
                prominence=float(args.prominence),
                peak_distance=int(args.peak_distance),
            )
            
            num_rings_detected = int(len(radii))
            ring_count_list.append(num_rings_detected)
            
            if len(radii) < 5:
                # Too few rings for reliable fitting
                continue
            
            radii_fit = radii[: int(min(len(radii), int(args.k_fit)))]
            slope_px2, r2 = _fit_r2_k(radii_fit)

        R_est: Optional[float] = None
        rel_err: Optional[float] = None

        if not np.isfinite(pixel_size_m) or pixel_size_m <= 0:
            print("[Warning] Missing pixel_size_m, skipping R error statistics.", file=sys.stderr)
        else:
            # Estimate R from fitted slope
            # r² = (m × λ × R) / n => slope_m² = λ × R / n => R = slope_m² × n / λ
            slope_m2 = slope_px2 * (pixel_size_m ** 2)
            R_est = float(slope_m2 * n / max(lam, 1e-12))
            rel_err = float(abs(R_est - R_true) / max(R_true, 1e-12))
            rel_err_list.append(rel_err)

        r2_list.append(r2)

        # Record per-sample result for JSONL
        rec = {
            "type": "item",
            "mode": str(args.mode),
            "labels": str(labels_path).replace("\\", "/"),
            "dataset_root": str(dataset_root).replace("\\", "/"),
            "split": str(obj.get("split", split)),
            "index": int(obj.get("index", -1)),
            "image": str(obj.get("image", "")),
            "image_abs": str(img_path).replace("\\", "/") if img_path else None,
            "r2": float(r2),
            "slope_px2": float(slope_px2),
            "pixel_size_m": float(pixel_size_m) if np.isfinite(pixel_size_m) else None,
            "wavelength_m": float(lam),
            "refractive_index": float(n),
            "R_true_m": float(R_true),
            "R_est_m": R_est,
            "R_rel_err": rel_err,
            "num_rings_detected": num_rings_detected,
            "k_fit": int(args.k_fit) if args.mode == "image" else None,
            "r_min": int(args.r_min) if args.mode == "image" else None,
            "r_max": int(args.r_max) if args.mode == "image" else None,
            "smooth_sigma": float(args.smooth_sigma) if args.mode == "image" else None,
            "bg_sigma": float(args.bg_sigma) if args.mode == "image" else None,
            "prominence": float(args.prominence) if args.mode == "image" else None,
            "peak_distance": int(args.peak_distance) if args.mode == "image" else None,
        }
        per_item_records.append(rec)

    # Print summary statistics
    r2_arr = np.array(r2_list, dtype=np.float64)
    if len(r2_arr) == 0:
        print(f"[PhysicsCheck] mode={args.mode}  used=0/{len(items)}  (no valid fits)")
    else:
        print(f"[PhysicsCheck] mode={args.mode}  used={len(r2_arr)}/{len(items)}  "
              f"r2_mean={r2_arr.mean():.6f}  r2_min={r2_arr.min():.6f}")
    
    if rel_err_list:
        e = np.array(rel_err_list, dtype=np.float64)
        print(f"[PhysicsCheck] R_rel_err: mean={e.mean():.6e}  "
              f"p95={np.quantile(e, 0.95):.6e}  max={e.max():.6e}")
    else:
        print("[PhysicsCheck] Could not compute R relative error (missing pixel_size_m).")

    if args.mode == "image" and ring_count_list:
        rc = np.array(ring_count_list, dtype=np.int32)
        print(f"[FringeCount] items={len(rc)}  mean={rc.mean():.2f}  "
              f"p10={np.quantile(rc, 0.10):.0f}  p50={np.quantile(rc, 0.50):.0f}  "
              f"p90={np.quantile(rc, 0.90):.0f}  min={rc.min()}  max={rc.max()}")

    # Save JSONL outputs (default: enabled)
    if save_jsonl and output_jsonl:
        summary: Dict[str, Any] = {
            "type": "summary",
            "mode": str(args.mode),
            "labels": str(labels_path).replace("\\", "/"),
            "dataset_root": str(dataset_root).replace("\\", "/"),
            "split": split,
            "max_items": int(args.max_items),
            "used": int(len(r2_list)),
            "total_scanned": int(len(items)),
            "r2_mean": float(r2_arr.mean()) if len(r2_arr) else None,
            "r2_min": float(r2_arr.min()) if len(r2_arr) else None,
        }
        if rel_err_list:
            e = np.array(rel_err_list, dtype=np.float64)
            summary.update(
                {
                    "R_rel_err_mean": float(e.mean()),
                    "R_rel_err_p50": float(np.quantile(e, 0.50)),
                    "R_rel_err_p95": float(np.quantile(e, 0.95)),
                    "R_rel_err_max": float(e.max()),
                    "R_rel_err_n": int(len(e)),
                }
            )
        if args.mode == "image" and ring_count_list:
            rc = np.array(ring_count_list, dtype=np.int32)
            summary.update(
                {
                    "num_rings_detected_mean": float(rc.mean()),
                    "num_rings_detected_p10": float(np.quantile(rc, 0.10)),
                    "num_rings_detected_p50": float(np.quantile(rc, 0.50)),
                    "num_rings_detected_p90": float(np.quantile(rc, 0.90)),
                    "num_rings_detected_min": int(rc.min()),
                    "num_rings_detected_max": int(rc.max()),
                    "num_rings_detected_n": int(len(rc)),
                }
            )

        if args.append_jsonl:
            for rec in per_item_records:
                _append_jsonl(output_jsonl, rec)
            _append_jsonl(output_jsonl, summary)
            # Also save to result folder
            if result_jsonl:
                for rec in per_item_records:
                    _append_jsonl(result_jsonl, rec)
                _append_jsonl(result_jsonl, summary)
        else:
            _overwrite_jsonl(output_jsonl, per_item_records + [summary])
            # Also save to result folder
            if result_jsonl:
                _overwrite_jsonl(result_jsonl, per_item_records + [summary])

        print(f"[Saved] {len(per_item_records)} items + summary -> {str(output_jsonl).replace('\\', '/')}")
        if result_jsonl:
            print(f"[Saved] Copy -> {str(result_jsonl).replace('\\', '/')}")


if __name__ == "__main__":
    main()
