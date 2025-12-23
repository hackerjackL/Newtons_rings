from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .base import Prediction
from .radial_fit import _to_gray01, _radial_profile, _detect_rings_from_profile


@dataclass
class LeastSquaresFitBaseline:
    """
    Direct least-squares fitting baseline:
    - Detects ring radii using radial profile + peak detection
    - Directly fits r^2 vs m (ring order) using least squares
    - Estimates R from the fitted slope
    - More direct than radial_fit, uses all detected rings for fitting
    """

    r_min: int = 12
    r_max: int = 240
    center_search: bool = True
    center_search_max_abs_px: int = 24
    center_search_step_px: int = 2

    # Profile / peak detection params
    smooth_sigma: float = 1.2
    bg_sigma: float = 18.0
    prominence: float = 0.0
    peak_distance: int = 4
    
    # Fitting params
    min_rings_for_fit: int = 3  # Minimum number of rings required for fitting
    use_all_rings: bool = True  # If True, use all detected rings; if False, use first k_fit
    k_fit: int = 15  # Only used if use_all_rings=False
    
    t4_match_tol_px: float = 2.0

    @property
    def name(self) -> str:
        return "least_squares_fit"

    def _estimate_R_from_radii_direct(
        self,
        radii_px: np.ndarray,
        *,
        pixel_size_m: float,
        wavelength_m: float,
        refractive_index: float,
    ) -> float:
        """
        Direct least-squares fit of r^2 vs m.
        
        Using r_m^2 = (m * λ * R) / n * pixel_size^2
        => R = (slope * n * pixel_size^2) / λ
        where slope is from fitting r^2 = slope * m + intercept
        """
        if radii_px.size < int(self.min_rings_for_fit):
            return float("nan")

        # Use all rings or first k_fit
        if bool(self.use_all_rings):
            r = radii_px
        else:
            k = int(max(int(self.min_rings_for_fit), int(self.k_fit)))
            r = radii_px[:k]

        if r.size < int(self.min_rings_for_fit):
            return float("nan")

        # Ring orders: m = 1, 2, 3, ...
        m = np.arange(1, r.size + 1, dtype=np.float64)
        r_squared = (r.astype(np.float64) ** 2)

        # Linear fit: r^2 = slope * m + intercept
        # Using least squares: [m, 1] @ [slope, intercept]^T = r^2
        A = np.vstack([m, np.ones_like(m)]).T
        result = np.linalg.lstsq(A, r_squared, rcond=None)
        
        if len(result[0]) < 2:
            return float("nan")
        
        slope, intercept = result[0]

        # Estimate R from slope
        # r^2 = (m * λ * R) / n * pixel_size^2
        # slope = (λ * R) / n * pixel_size^2
        # R = slope * n * pixel_size^2 / λ
        R = float(slope) * float(refractive_index) * (float(pixel_size_m) ** 2) / max(float(wavelength_m), 1e-18)
        
        return R

    def _center_score(self, img01: np.ndarray, cx: float, cy: float, r_min: int, r_max: int) -> float:
        """Score a candidate center by how 'ringy' its radial profile is."""
        _, prof = _radial_profile(img01, cx=cx, cy=cy)
        r_max_eff = int(min(r_max, prof.size - 1))
        r_min_eff = int(max(0, r_min))
        if r_max_eff <= r_min_eff + 10:
            return -1e9
        roi = prof[r_min_eff : r_max_eff + 1]
        bg = gaussian_filter1d(roi, sigma=18.0, mode="nearest")
        d = roi - bg
        d = gaussian_filter1d(d, sigma=1.2, mode="nearest")
        return float(np.mean(d * d))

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
        
        # RAW mosaic artifacts: mild blur
        if img.ndim == 2 and img.dtype == np.uint16:
            img01 = gaussian_filter1d(img01, sigma=0.7, mode="nearest")

        h, w = img01.shape
        cx0 = (w - 1) / 2.0
        cy0 = (h - 1) / 2.0

        # Center search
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
                    sc = self._center_score(img01, tx, ty, r_min=int(self.r_min), r_max=int(self.r_max))
                    if sc > best:
                        best = sc
                        best_xy = (tx, ty)
            cx, cy = best_xy

        # Compute radial profile
        _, prof = _radial_profile(img01, cx=cx, cy=cy)
        r_max_eff = int(min(self.r_max, prof.size - 1))
        
        # Detect ring radii
        radii_px = _detect_rings_from_profile(
            prof,
            r_min=int(self.r_min),
            r_max=r_max_eff,
            smooth_sigma=float(self.smooth_sigma),
            bg_sigma=float(self.bg_sigma),
            prominence=float(self.prominence),
            peak_distance=int(self.peak_distance),
        )

        if radii_px.size < int(self.min_rings_for_fit):
            return Prediction(
                index=int(index),
                pred_R_m=float("nan"),
                pred_center_x_px=float(cx),
                pred_center_y_px=float(cy),
                pred_ring_radii_px=[float(r) for r in radii_px.tolist()] if radii_px.size else [],
                t4_match_tol_px=float(self.t4_match_tol_px),
            )

        # Direct least-squares fit
        R_pred = self._estimate_R_from_radii_direct(
            radii_px,
            pixel_size_m=float(pixel_size_m),
            wavelength_m=float(wavelength_m),
            refractive_index=float(refractive_index),
        )

        if not np.isfinite(R_pred):
            R_pred = float("nan")

        return Prediction(
            index=int(index),
            pred_R_m=float(R_pred),
            pred_center_x_px=float(cx),
            pred_center_y_px=float(cy),
            pred_ring_radii_px=[float(r) for r in radii_px.tolist()],
            t4_match_tol_px=float(self.t4_match_tol_px),
        )

