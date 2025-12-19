#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Process Real Newton's Rings Images (Images Only, No Labels)

This tool processes real experimental images and can:
1. Estimate parameters (R, center, wavelength) from images
2. Generate aligned simulated data matching real images
3. Extract ring radii and physical parameters

Usage:
    # Process a single image with known wavelength
    python tools/process_real_images.py \
        --image path/to/real_image.png \
        --wavelength_nm 589.3 \
        --pixel_size_m 3.45e-6 \
        --output_dir output/real_processed

    # Process a directory of images
    python tools/process_real_images.py \
        --image_dir path/to/real_images/ \
        --wavelength_nm 589.3 \
        --pixel_size_m 3.45e-6 \
        --output_dir output/real_processed

    # Generate aligned simulated data
    python tools/process_real_images.py \
        --image_dir path/to/real_images/ \
        --wavelength_nm 589.3 \
        --pixel_size_m 3.45e-6 \
        --generate_aligned \
        --output_dir output/aligned_sim

Author: Anonymous
License: MIT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from tqdm import tqdm


def _radial_profile(
    img01: np.ndarray,
    cx: float,
    cy: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute azimuthal average (radial profile) of an image."""
    h, w = img01.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    bin_idx = rr.astype(np.int32).ravel()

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


def _detect_ring_radii(
    img_uint: np.ndarray,
    cx: float,
    cy: float,
    r_min: int = 12,
    r_max: int = 250,
    smooth_sigma: float = 1.5,
    bg_sigma: float = 35.0,
    prominence: float = 0.0,
    peak_distance: int = 3,
) -> np.ndarray:
    """
    Detect ring radii from a Newton's rings image.
    
    Returns:
        Array of detected ring radii in pixels
    """
    # Normalize image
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

    r_px, prof = _radial_profile(img01, cx=cx, cy=cy)
    r_max = min(int(r_max), int(r_px[-1]))
    r_min = max(0, int(r_min))
    
    if r_max <= r_min + 5:
        return np.array([], dtype=np.float64)

    prof_roi = prof[: r_max + 1]
    
    # Background subtraction
    bg = gaussian_filter1d(prof_roi, sigma=float(bg_sigma), mode="nearest")
    d = prof_roi - bg
    d = gaussian_filter1d(d, sigma=float(smooth_sigma), mode="nearest")

    # Extract ROI for peak detection
    roi = d[r_min : r_max + 1]
    
    # Adaptive prominence
    prom = float(prominence) if prominence > 0 else float(max(0.0015, 0.35 * np.std(roi)))
    dist = int(max(1, peak_distance))
    
    # Detect both minima and maxima
    peaks_min, _ = find_peaks(-roi, prominence=prom, distance=dist)
    peaks_max, _ = find_peaks(roi, prominence=prom, distance=dist)
    peaks = peaks_min if len(peaks_min) >= len(peaks_max) else peaks_max
    
    if len(peaks) == 0:
        return np.array([], dtype=np.float64)

    radii = peaks.astype(np.float64) + float(r_min)
    return radii


def _estimate_center(img01: np.ndarray) -> Tuple[float, float]:
    """Estimate ring center from image."""
    h, w = img01.shape
    # Use image center as initial estimate
    # Could be improved with gradient-based center detection
    return (w - 1) / 2.0, (h - 1) / 2.0


def _fit_r2_k(r_px: np.ndarray) -> Tuple[float, float, float]:
    """
    Fit r² vs. k from detected ring radii.
    
    Returns:
        slope: Fitted slope (r²/k in px²)
        intercept: Fitted intercept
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
    
    return float(slope), float(intercept), float(r2)


def process_single_image(
    image_path: Path,
    wavelength_nm: float,
    pixel_size_m: float,
    refractive_index: float = 1.0,
    r_min: int = 12,
    r_max: int = 250,
) -> Dict:
    """
    Process a single real image and estimate parameters.
    
    Returns:
        Dictionary with estimated parameters and detected rings
    """
    img = np.array(Image.open(image_path))
    h, w = img.shape[:2]
    
    # Normalize to [0, 1]
    if img.ndim == 3:
        if img.dtype == np.uint16:
            img01 = img.astype(np.float64) / 65535.0
        else:
            img01 = img.astype(np.float64) / 255.0
        img01 = 0.2126 * img01[..., 0] + 0.7152 * img01[..., 1] + 0.0722 * img01[..., 2]
    else:
        if img.dtype == np.uint16:
            img01 = img.astype(np.float64) / 65535.0
        else:
            img01 = img.astype(np.float64) / 255.0
    
    # Estimate center
    cx, cy = _estimate_center(img01)
    
    # Detect rings
    radii = _detect_ring_radii(
        img,
        cx=cx,
        cy=cy,
        r_min=r_min,
        r_max=r_max,
    )
    
    if len(radii) < 3:
        return {
            "image_path": str(image_path),
            "success": False,
            "error": "Too few rings detected",
            "num_rings": len(radii),
        }
    
    # Fit r² vs. k
    radii_fit = radii[:min(len(radii), 20)]
    slope_px2, intercept, r2 = _fit_r2_k(radii_fit)
    
    # Estimate R: r² = (k × λ × R) / n => R = slope × n / λ
    wavelength_m = wavelength_nm * 1e-9
    slope_m2 = slope_px2 * (pixel_size_m ** 2)
    R_est = slope_m2 * refractive_index / max(wavelength_m, 1e-12)
    
    return {
        "image_path": str(image_path),
        "success": True,
        "estimated_R_m": float(R_est),
        "estimated_center_x_px": float(cx),
        "estimated_center_y_px": float(cy),
        "wavelength_nm": float(wavelength_nm),
        "wavelength_m": float(wavelength_m),
        "pixel_size_m": float(pixel_size_m),
        "refractive_index": float(refractive_index),
        "num_rings_detected": int(len(radii)),
        "ring_radii_px": [float(r) for r in radii.tolist()],
        "fit_slope_px2": float(slope_px2),
        "fit_intercept": float(intercept),
        "fit_r2": float(r2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process real Newton's rings images (images only, no labels)"
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Path to a single image file"
    )
    parser.add_argument(
        "--image_dir", type=str, default=None,
        help="Path to directory containing images"
    )
    parser.add_argument(
        "--wavelength_nm", type=float, required=True,
        help="Wavelength in nanometers (e.g., 589.3 for sodium)"
    )
    parser.add_argument(
        "--pixel_size_m", type=float, required=True,
        help="Pixel size in meters (e.g., 3.45e-6)"
    )
    parser.add_argument(
        "--refractive_index", type=float, default=1.0,
        help="Refractive index (default: 1.0 for air)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="output/real_processed",
        help="Output directory for results"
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
        "--generate_aligned", action="store_true",
        help="Generate aligned simulated data matching real images"
    )
    args = parser.parse_args()
    
    # Collect image paths
    image_paths: List[Path] = []
    if args.image:
        image_paths.append(Path(args.image))
    elif args.image_dir:
        image_dir = Path(args.image_dir)
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]:
            image_paths.extend(image_dir.glob(ext))
            image_paths.extend(image_dir.glob(ext.upper()))
    else:
        raise SystemExit("Please provide --image or --image_dir")
    
    if not image_paths:
        raise SystemExit("No images found")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process images
    results: List[Dict] = []
    for img_path in tqdm(image_paths, desc="Processing images"):
        try:
            result = process_single_image(
                image_path=img_path,
                wavelength_nm=args.wavelength_nm,
                pixel_size_m=args.pixel_size_m,
                refractive_index=args.refractive_index,
                r_min=args.r_min,
                r_max=args.r_max,
            )
            results.append(result)
        except Exception as e:
            results.append({
                "image_path": str(img_path),
                "success": False,
                "error": str(e),
            })
    
    # Save results
    results_json = output_dir / "results.json"
    results_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    
    # Save summary CSV
    import csv
    summary_csv = output_dir / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "image_path", "success", "estimated_R_m", "estimated_center_x_px",
            "estimated_center_y_px", "num_rings_detected", "fit_r2"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            if r.get("success"):
                writer.writerow({
                    "image_path": r["image_path"],
                    "success": r["success"],
                    "estimated_R_m": r.get("estimated_R_m", ""),
                    "estimated_center_x_px": r.get("estimated_center_x_px", ""),
                    "estimated_center_y_px": r.get("estimated_center_y_px", ""),
                    "num_rings_detected": r.get("num_rings_detected", ""),
                    "fit_r2": r.get("fit_r2", ""),
                })
    
    # Print summary
    successful = [r for r in results if r.get("success")]
    print(f"\n[Summary]")
    print(f"  Total images: {len(results)}")
    print(f"  Successful: {len(successful)}")
    print(f"  Failed: {len(results) - len(successful)}")
    
    if successful:
        R_vals = [r["estimated_R_m"] for r in successful]
        r2_vals = [r["fit_r2"] for r in successful]
        num_rings = [r["num_rings_detected"] for r in successful]
        
        print(f"\n[Statistics]")
        print(f"  R (m): mean={np.mean(R_vals):.6f}, std={np.std(R_vals):.6f}")
        print(f"  R² fit: mean={np.mean(r2_vals):.6f}, min={np.min(r2_vals):.6f}")
        print(f"  Rings detected: mean={np.mean(num_rings):.2f}, min={np.min(num_rings)}, max={np.max(num_rings)}")
    
    print(f"\n[Output] Results saved to: {output_dir}")
    print(f"  - results.json: Full results")
    print(f"  - summary.csv: Summary table")
    
    if args.generate_aligned:
        print(f"\n[Note] --generate_aligned is not yet implemented.")
        print(f"  Use the estimated parameters to create aligned config files manually.")


if __name__ == "__main__":
    main()
