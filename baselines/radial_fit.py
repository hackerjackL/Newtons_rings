"""
Radial Fit Baseline Method

Traditional (non-learning) baseline that:
1. Computes radial average profile
2. Detects ring positions (peaks/valleys)
3. Fits r² vs. k to estimate curvature radius
4. Estimates center via iterative refinement (optional)

This serves as the primary traditional baseline for the benchmark.

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, center_of_mass
from scipy.signal import find_peaks

from baselines.base import BaselineMethod, Prediction


class RadialFitBaseline(BaselineMethod):
    """
    Traditional baseline using radial profile analysis.
    
    Parameters:
        r_min: Minimum radius for ring detection (pixels)
        r_max: Maximum radius for ring detection (pixels)
        smooth_sigma: Gaussian smoothing for radial profile
        bg_sigma: Background estimation sigma
        prominence: Peak detection prominence (0 = adaptive)
        peak_distance: Minimum distance between peaks
        k_fit: Number of rings to use for fitting
        center_refine_iters: Number of center refinement iterations
    """
    
    def __init__(
        self,
        r_min: int = 12,
        r_max: int = 240,
        smooth_sigma: float = 1.5,
        bg_sigma: float = 35.0,
        prominence: float = 0.0,
        peak_distance: int = 3,
        k_fit: int = 15,
        center_refine_iters: int = 0,
    ):
        self.r_min = r_min
        self.r_max = r_max
        self.smooth_sigma = smooth_sigma
        self.bg_sigma = bg_sigma
        self.prominence = prominence
        self.peak_distance = peak_distance
        self.k_fit = k_fit
        self.center_refine_iters = center_refine_iters
    
    @property
    def name(self) -> str:
        return "RadialFit"
    
    def _radial_profile(
        self,
        img01: np.ndarray,
        cx: float,
        cy: float,
        max_r: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute azimuthal average at each radius."""
        h, w = img01.shape
        yy, xx = np.indices((h, w), dtype=np.float64)
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        bin_idx = rr.astype(np.int32).ravel()
        
        valid = bin_idx <= max_r
        bin_idx = bin_idx[valid]
        vals = img01.ravel()[valid]
        
        s = np.bincount(bin_idx, weights=vals, minlength=max_r + 1)
        c = np.bincount(bin_idx, minlength=max_r + 1)
        prof = s / np.maximum(c, 1)
        r_px = np.arange(len(prof), dtype=np.float64)
        
        return r_px, prof
    
    def _detect_rings(
        self,
        img01: np.ndarray,
        cx: float,
        cy: float,
    ) -> np.ndarray:
        """Detect ring radii from radial profile."""
        h, w = img01.shape
        max_r = min(
            int(cx), int(cy),
            int(w - 1 - cx), int(h - 1 - cy),
            self.r_max
        )
        
        if max_r <= self.r_min + 5:
            return np.array([], dtype=np.float64)
        
        r_px, prof = self._radial_profile(img01, cx, cy, max_r)
        prof_roi = prof[: max_r + 1]
        
        # Background subtraction
        bg = gaussian_filter1d(prof_roi, sigma=self.bg_sigma, mode="nearest")
        d = prof_roi - bg
        d = gaussian_filter1d(d, sigma=self.smooth_sigma, mode="nearest")
        
        # Extract ROI
        roi = d[self.r_min : max_r + 1]
        
        # Adaptive prominence
        prom = self.prominence if self.prominence > 0 else max(0.002, 0.5 * np.std(roi))
        
        # Detect peaks (try both minima and maxima)
        peaks_min, _ = find_peaks(-roi, prominence=prom, distance=self.peak_distance)
        peaks_max, _ = find_peaks(roi, prominence=prom, distance=self.peak_distance)
        peaks = peaks_min if len(peaks_min) >= len(peaks_max) else peaks_max
        
        if len(peaks) == 0:
            return np.array([], dtype=np.float64)
        
        radii = peaks.astype(np.float64) + float(self.r_min)
        return radii
    
    def _fit_r2_k(self, radii: np.ndarray) -> Tuple[float, float]:
        """Fit r² = slope × k + intercept."""
        k = np.arange(1, len(radii) + 1, dtype=np.float64)
        y = radii ** 2
        
        A = np.vstack([k, np.ones_like(k)]).T
        slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
        
        return float(slope), float(intercept)
    
    def _refine_center(
        self,
        img01: np.ndarray,
        cx_init: float,
        cy_init: float,
        n_iters: int = 3
    ) -> Tuple[float, float]:
        """
        Iteratively refine center estimate.
        
        Uses center of mass of gradient magnitude as refinement target.
        """
        if n_iters <= 0:
            return cx_init, cy_init
        
        cx, cy = cx_init, cy_init
        h, w = img01.shape
        
        # Compute gradient magnitude
        gy, gx = np.gradient(img01)
        grad_mag = np.sqrt(gx**2 + gy**2)
        
        for _ in range(n_iters):
            # Create distance-weighted mask centered at current estimate
            yy, xx = np.indices((h, w), dtype=np.float64)
            rr = np.sqrt((xx - cx)**2 + (yy - cy)**2)
            
            # Weight by gradient magnitude, suppress distant regions
            r_cutoff = min(cx, cy, w - cx, h - cy, self.r_max)
            mask = (rr < r_cutoff) * grad_mag
            
            if mask.sum() > 0:
                cy_new, cx_new = center_of_mass(mask)
                if np.isfinite(cx_new) and np.isfinite(cy_new):
                    cx, cy = cx_new, cy_new
        
        return cx, cy
    
    def predict_single(
        self,
        image: np.ndarray,
        pixel_size_m: float,
        wavelength_m: float,
        refractive_index: float,
        index: int = 0,
    ) -> Prediction:
        """
        Predict curvature radius and center for a single image.
        """
        # Normalize image (support grayscale, Bayer mosaic, or RGB)
        if image.ndim == 3 and image.shape[2] == 3:
            if image.dtype == np.uint16:
                rgb01 = image.astype(np.float64) / 65535.0
            else:
                rgb01 = image.astype(np.float64) / 255.0
            # Luma (linear) for ring detection
            img01 = 0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]
        else:
            if image.dtype == np.uint16:
                img01 = image.astype(np.float64) / 65535.0
            else:
                img01 = image.astype(np.float64) / 255.0
        
        h, w = img01.shape
        
        # Initial center estimate (image center)
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        
        # Optional center refinement
        if self.center_refine_iters > 0:
            cx, cy = self._refine_center(img01, cx, cy, self.center_refine_iters)
        
        # Detect rings
        radii = self._detect_rings(img01, cx, cy)
        
        if len(radii) < 3:
            # Fallback: return default values
            return Prediction(
                index=index,
                pred_R_m=0.5,  # Default fallback
                pred_center_x_px=cx,
                pred_center_y_px=cy,
                confidence=0.0,
                pred_ring_radii_px=[],
            )
        
        # Fit r² vs. k
        radii_fit = radii[:min(len(radii), self.k_fit)]
        slope_px2, _ = self._fit_r2_k(radii_fit)
        
        # Estimate R: r² = (k × λ × R) / n => R = slope × n / λ
        slope_m2 = slope_px2 * (pixel_size_m ** 2)
        R_est = slope_m2 * refractive_index / max(wavelength_m, 1e-12)
        
        # Confidence based on number of detected rings
        confidence = min(1.0, len(radii) / 20.0)
        
        return Prediction(
            index=index,
            pred_R_m=float(R_est),
            pred_center_x_px=float(cx),
            pred_center_y_px=float(cy),
            confidence=float(confidence),
            pred_ring_radii_px=[float(x) for x in radii_fit.tolist()],
        )

