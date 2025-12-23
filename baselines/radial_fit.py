from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .base import Prediction


def _to_gray01(img_uint: np.ndarray) -> np.ndarray:
    """Convert uint8/uint16 grayscale or RGB to float64 in [0,1]."""
    if img_uint.ndim == 3 and img_uint.shape[2] == 3:
        if img_uint.dtype == np.uint16:
            rgb01 = img_uint.astype(np.float64) / 65535.0
        else:
            rgb01 = img_uint.astype(np.float64) / 255.0
        # Rec.709 luminance
        return (
            0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]
        )
    if img_uint.dtype == np.uint16:
        return img_uint.astype(np.float64) / 65535.0
    return img_uint.astype(np.float64) / 255.0


def _radial_profile(img01: np.ndarray, cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray]:
    """Azimuthal average profile."""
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


def _detect_rings_from_profile(
    prof: np.ndarray,
    r_min: int,
    r_max: int,
    *,
    smooth_sigma: float,
    bg_sigma: float,
    prominence: float,
    peak_distance: int,
) -> np.ndarray:
    """Detect ring radii using peaks/minima on background-subtracted profile."""
    r_min = int(max(0, r_min))
    r_max = int(min(int(r_max), int(prof.size - 1)))
    if r_max <= r_min + 5:
        return np.array([], dtype=np.float64)

    prof_roi = prof[: r_max + 1]
    bg = gaussian_filter1d(prof_roi, sigma=float(bg_sigma), mode="nearest")
    d = prof_roi - bg
    d = gaussian_filter1d(d, sigma=float(smooth_sigma), mode="nearest")
    roi = d[r_min : r_max + 1]

    prom = float(prominence) if prominence > 0 else float(max(0.0015, 0.35 * np.std(roi)))
    dist = int(max(1, peak_distance))

    # Try both minima and maxima; pick the one with more detections.
    peaks_min, _ = find_peaks(-roi, prominence=prom, distance=dist)
    peaks_max, _ = find_peaks(roi, prominence=prom, distance=dist)
    peaks = peaks_min if len(peaks_min) >= len(peaks_max) else peaks_max
    if len(peaks) == 0:
        return np.array([], dtype=np.float64)

    return peaks.astype(np.float64) + float(r_min)


def _estimate_R_from_radii(
    radii_px: np.ndarray,
    *,
    pixel_size_m: float,
    wavelength_m: float,
    refractive_index: float,
    k_fit: int,
) -> float:
    """
    Estimate curvature radius R from detected ring radii.

    Using r_k^2 ≈ slope * k + intercept, where slope ≈ (λ R / n) / pixel_size^2
    => R ≈ slope * pixel_size^2 * n / λ
    """
    if radii_px.size < 3:
        return float("nan")
    k_fit = int(max(3, k_fit))
    r = radii_px[:k_fit]
    k = np.arange(1, r.size + 1, dtype=np.float64)
    y = (r.astype(np.float64) ** 2)
    A = np.vstack([k, np.ones_like(k)]).T
    slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    R = float(slope) * float(pixel_size_m) ** 2 * float(refractive_index) / max(float(wavelength_m), 1e-18)
    return R


def _center_score(img01: np.ndarray, cx: float, cy: float, r_min: int, r_max: int) -> float:
    """
    Score a candidate center by how 'ringy' its radial profile is.
    We use high-frequency energy of background-subtracted profile within ROI.
    """
    _, prof = _radial_profile(img01, cx=cx, cy=cy)
    r_max = int(min(r_max, prof.size - 1))
    r_min = int(max(0, r_min))
    if r_max <= r_min + 10:
        return -1e9
    roi = prof[r_min : r_max + 1]
    bg = gaussian_filter1d(roi, sigma=18.0, mode="nearest")
    d = roi - bg
    d = gaussian_filter1d(d, sigma=1.2, mode="nearest")
    return float(np.mean(d * d))


@dataclass
class RadialFitBaseline:
    """
    A minimal, reproducible baseline:
    - coarse center search around image center (optional)
    - radial profile + peak detection to get ring radii
    - linear fit of r^2 vs ring index to estimate R
    """

    r_min: int = 12
    r_max: int = 240
    k_fit: int = 15
    center_search: bool = True
    center_search_max_abs_px: int = 24
    center_search_step_px: int = 2

    # profile / peak params
    smooth_sigma: float = 1.2
    bg_sigma: float = 18.0
    prominence: float = 0.0
    peak_distance: int = 4
    t4_match_tol_px: float = 2.0

    @property
    def name(self) -> str:
        return "radial_fit"

    def predict_single(
        self,
        *,
        image: np.ndarray,
        pixel_size_m: float,
        wavelength_m: float,
        refractive_index: float,
        index: int,
    ) -> Prediction:
        img = np.asarray(image)
        img01 = _to_gray01(img)
        # RAW mosaic artifacts: mild 1D blur stabilizes profile
        if img.ndim == 2 and img.dtype == np.uint16:
            img01 = gaussian_filter1d(img01, sigma=0.7, mode="nearest")

        h, w = img01.shape
        cx0 = (w - 1) / 2.0
        cy0 = (h - 1) / 2.0

        cx, cy = cx0, cy0
        if bool(self.center_search):
            best = -1e18
            best_xy = (cx0, cy0)
            R = int(max(0, self.center_search_max_abs_px))
            step = int(max(1, self.center_search_step_px))
            for dy in range(-R, R + 1, step):
                for dx in range(-R, R + 1, step):
                    tx = cx0 + float(dx)
                    ty = cy0 + float(dy)
                    if tx < 1 or ty < 1 or tx > (w - 2) or ty > (h - 2):
                        continue
                    sc = _center_score(img01, tx, ty, r_min=self.r_min, r_max=self.r_max)
                    if sc > best:
                        best = sc
                        best_xy = (tx, ty)
            cx, cy = best_xy

        _, prof = _radial_profile(img01, cx=cx, cy=cy)
        r_max_eff = int(min(self.r_max, prof.size - 1))
        radii_px = _detect_rings_from_profile(
            prof,
            r_min=int(self.r_min),
            r_max=r_max_eff,
            smooth_sigma=float(self.smooth_sigma),
            bg_sigma=float(self.bg_sigma),
            prominence=float(self.prominence),
            peak_distance=int(self.peak_distance),
        )

        R_pred = _estimate_R_from_radii(
            radii_px,
            pixel_size_m=float(pixel_size_m),
            wavelength_m=float(wavelength_m),
            refractive_index=float(refractive_index),
            k_fit=int(self.k_fit),
        )
        if not np.isfinite(R_pred):
            # fall back to a conservative value rather than crashing evaluator
            R_pred = float("nan")

        return Prediction(
            index=int(index),
            pred_R_m=float(R_pred),
            pred_center_x_px=float(cx),
            pred_center_y_px=float(cy),
            pred_ring_radii_px=[float(x) for x in radii_px.tolist()] if radii_px.size else [],
            t4_match_tol_px=float(self.t4_match_tol_px),
        )


