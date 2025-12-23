from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore

from .base import Prediction
from .radial_fit import _to_gray01, _estimate_R_from_radii


@dataclass
class HoughCirclesBaseline:
    """
    Hough transform circle detection baseline:
    - Uses OpenCV HoughCircles to detect circular rings
    - Estimates center from detected circles
    - Estimates R from ring radii using r^2 vs m linear fit
    """

    min_radius: int = 10
    max_radius: int = 250
    param1: float = 50.0  # Upper threshold for edge detection
    param2: float = 30.0  # Accumulator threshold for center detection
    min_distance: int = 10  # Minimum distance between circle centers
    k_fit: int = 15  # Number of rings to use for R estimation
    t4_match_tol_px: float = 2.0

    @property
    def name(self) -> str:
        return "hough_circles"

    def predict_single(
        self,
        *,
        image: np.ndarray,
        pixel_size_m: float,
        wavelength_m: float,
        refractive_index: float,
        index: int,
    ) -> Prediction:
        if cv2 is None:
            raise ImportError("OpenCV (cv2) is required for HoughCirclesBaseline. Install with: pip install opencv-python")

        img = np.asarray(image)
        img01 = _to_gray01(img)
        
        # Convert to uint8 for OpenCV
        img_uint8 = (img01 * 255.0).astype(np.uint8)
        
        h, w = img_uint8.shape
        cx0 = (w - 1) / 2.0
        cy0 = (h - 1) / 2.0

        # Detect circles using Hough transform
        circles = cv2.HoughCircles(
            img_uint8,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=int(self.min_distance),
            param1=float(self.param1),
            param2=float(self.param2),
            minRadius=int(self.min_radius),
            maxRadius=int(self.max_radius),
        )

        if circles is None or len(circles[0]) == 0:
            # Fallback: return center estimate and NaN for R
            return Prediction(
                index=int(index),
                pred_R_m=float("nan"),
                pred_center_x_px=float(cx0),
                pred_center_y_px=float(cy0),
                pred_ring_radii_px=[],
                t4_match_tol_px=float(self.t4_match_tol_px),
            )

        circles = circles[0]  # Shape: (n_circles, 3) where each row is [x, y, radius]
        
        # Extract centers and radii
        centers = circles[:, :2]  # (n, 2)
        radii = circles[:, 2]  # (n,)

        # Estimate center: weighted average of detected circle centers (weighted by radius)
        # or simple mean if that fails
        if len(centers) > 0:
            weights = radii / (np.sum(radii) + 1e-10)
            cx = float(np.sum(centers[:, 0] * weights))
            cy = float(np.sum(centers[:, 1] * weights))
        else:
            cx, cy = float(cx0), float(cy0)

        # Sort radii and use for R estimation
        radii_sorted = np.sort(radii)
        
        # Estimate R from detected radii
        R_pred = _estimate_R_from_radii(
            radii_sorted,
            pixel_size_m=float(pixel_size_m),
            wavelength_m=float(wavelength_m),
            refractive_index=float(refractive_index),
            k_fit=int(self.k_fit),
        )

        if not np.isfinite(R_pred):
            R_pred = float("nan")

        return Prediction(
            index=int(index),
            pred_R_m=float(R_pred),
            pred_center_x_px=float(cx),
            pred_center_y_px=float(cy),
            pred_ring_radii_px=[float(r) for r in radii_sorted.tolist()],
            t4_match_tol_px=float(self.t4_match_tol_px),
        )

