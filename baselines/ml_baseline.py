"""
Machine Learning Baselines

Traditional ML methods (Random Forest, SVR, XGBoost, etc.) for Newton's Rings regression.
All methods use extracted features from images + public constants.
"""

from __future__ import annotations

import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.svm import SVR
    from sklearn.linear_model import Ridge
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.base import BaselineMethod, Prediction
from baselines.ml_features import extract_image_features
from baselines.radial_fit import _to_gray01, _center_score, _radial_profile


@dataclass
class MLBaseline(BaselineMethod):
    """
    Base class for machine learning baselines.
    
    All ML baselines:
    1. Extract features from image + public constants
    2. Use trained ML model to predict R and center
    3. Follow BaselineMethod protocol (no ground truth during inference)
    """
    
    model_type: str  # "random_forest", "svr", "xgboost", "gradient_boosting", "ridge"
    model_path: Optional[Path] = None
    center_model_path: Optional[Path] = None  # Separate model for center prediction
    
    # Model hyperparameters
    n_estimators: int = 100
    max_depth: Optional[int] = None
    learning_rate: float = 0.1
    C: float = 1.0  # For SVR
    alpha: float = 1.0  # For Ridge
    
    def __post_init__(self):
        self.model_R = None
        self.model_cx = None
        self.model_cy = None
        self._load_models()
    
    def _load_models(self) -> None:
        """Load trained models."""
        if self.model_path and self.model_path.exists():
            with open(self.model_path, "rb") as f:
                models = pickle.load(f)
                self.model_R = models.get("R")
                self.model_cx = models.get("cx")
                self.model_cy = models.get("cy")
        else:
            # Create untrained models (for testing)
            self.model_R = self._create_model()
            self.model_cx = self._create_model()
            self.model_cy = self._create_model()
    
    def _create_model(self):
        """Create model instance based on model_type."""
        if not HAS_SKLEARN:
            raise ImportError("scikit-learn required for ML baselines")
        
        if self.model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=42,
                n_jobs=-1,
            )
        elif self.model_type == "svr":
            return SVR(C=self.C, kernel="rbf", gamma="scale")
        elif self.model_type == "gradient_boosting":
            return GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth or 3,
                learning_rate=self.learning_rate,
                random_state=42,
            )
        elif self.model_type == "ridge":
            return Ridge(alpha=self.alpha, random_state=42)
        elif self.model_type == "xgboost":
            if not HAS_XGBOOST:
                raise ImportError("xgboost required for XGBoost baseline")
            return xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth or 6,
                learning_rate=self.learning_rate,
                random_state=42,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    @property
    def name(self) -> str:
        return f"ML_{self.model_type}"
    
    def _estimate_center(self, img01: np.ndarray) -> tuple[float, float]:
        """Estimate center using grid search + radial profile scoring."""
        h, w = img01.shape
        r_min = 12
        r_max = min(250, int(min(w, h) / 2) - 10)
        
        # Coarse grid search
        step = max(8, w // 32)
        best_score = -1e9
        best_cx, best_cy = w / 2.0, h / 2.0
        
        for cx in range(step, w - step, step):
            for cy in range(step, h - step, step):
                score = _center_score(img01, float(cx), float(cy), r_min, r_max)
                if score > best_score:
                    best_score = score
                    best_cx, best_cy = float(cx), float(cy)
        
        # Fine search around best
        fine_step = step // 2
        for cx in range(int(best_cx - step), int(best_cx + step), fine_step):
            for cy in range(int(best_cy - step), int(best_cy + step), fine_step):
                if 0 <= cx < w and 0 <= cy < h:
                    score = _center_score(img01, float(cx), float(cy), r_min, r_max)
                    if score > best_score:
                        best_score = score
                        best_cx, best_cy = float(cx), float(cy)
        
        return best_cx, best_cy
    
    def predict_single(
        self,
        *,
        image: np.ndarray,
        pixel_size_m: float,
        wavelength_m: float,
        refractive_index: float,
        index: int,
    ) -> Prediction:
        """Predict using ML model."""
        img01 = _to_gray01(image)
        h, w = img01.shape
        
        # Estimate center first
        cx, cy = self._estimate_center(img01)
        
        # Extract features
        features = extract_image_features(
            image,
            cx,
            cy,
            pixel_size_m,
            wavelength_m,
            refractive_index,
        )
        
        # Predict R
        if self.model_R is not None:
            pred_R_m = float(self.model_R.predict([features])[0])
        else:
            # Fallback: use radial fit
            r_px, prof = _radial_profile(img01, cx, cy)
            r_min, r_max = 12, min(250, int(min(w, h) / 2) - 10)
            from scipy.signal import find_peaks
            from scipy.ndimage import gaussian_filter1d
            bg = gaussian_filter1d(prof, sigma=18.0, mode="nearest")
            d = prof - bg
            d = gaussian_filter1d(d, sigma=1.5, mode="nearest")
            roi = d[r_min:r_max+1]
            peaks, _ = find_peaks(roi, prominence=0.001, distance=3)
            if len(peaks) >= 3:
                radii_px = peaks.astype(np.float64) + float(r_min)
                from baselines.radial_fit import _estimate_R_from_radii
                pred_R_m = _estimate_R_from_radii(
                    radii_px,
                    pixel_size_m=pixel_size_m,
                    wavelength_m=wavelength_m,
                    refractive_index=refractive_index,
                    k_fit=min(10, len(peaks)),
                )
            else:
                pred_R_m = 0.01  # Default fallback
        
        # Predict center (if model available)
        if self.model_cx is not None and self.model_cy is not None:
            pred_cx = float(self.model_cx.predict([features])[0])
            pred_cy = float(self.model_cy.predict([features])[0])
        else:
            pred_cx, pred_cy = cx, cy
        
        # Clamp predictions
        pred_R_m = max(1e-6, pred_R_m)
        pred_cx = max(0, min(w - 1, pred_cx))
        pred_cy = max(0, min(h - 1, pred_cy))
        
        return Prediction(
            index=int(index),
            pred_R_m=float(pred_R_m),
            pred_center_x_px=float(pred_cx),
            pred_center_y_px=float(pred_cy),
            pred_ring_radii_px=None,
            t4_match_tol_px=2.0,
        )


# Factory functions
def RandomForestBaseline(
    model_path: Optional[Path] = None,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
) -> MLBaseline:
    """Random Forest regression baseline."""
    return MLBaseline(
        model_type="random_forest",
        model_path=model_path,
        n_estimators=n_estimators,
        max_depth=max_depth,
    )


def SVRBaseline(
    model_path: Optional[Path] = None,
    C: float = 1.0,
) -> MLBaseline:
    """Support Vector Regression baseline."""
    return MLBaseline(
        model_type="svr",
        model_path=model_path,
        C=C,
    )


def XGBoostBaseline(
    model_path: Optional[Path] = None,
    n_estimators: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
) -> MLBaseline:
    """XGBoost regression baseline."""
    return MLBaseline(
        model_type="xgboost",
        model_path=model_path,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
    )


def GradientBoostingBaseline(
    model_path: Optional[Path] = None,
    n_estimators: int = 100,
    max_depth: int = 3,
    learning_rate: float = 0.1,
) -> MLBaseline:
    """Gradient Boosting regression baseline."""
    return MLBaseline(
        model_type="gradient_boosting",
        model_path=model_path,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
    )


def RidgeBaseline(
    model_path: Optional[Path] = None,
    alpha: float = 1.0,
) -> MLBaseline:
    """Ridge regression baseline."""
    return MLBaseline(
        model_type="ridge",
        model_path=model_path,
        alpha=alpha,
    )

