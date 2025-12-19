"""
Base Class for Benchmark Methods

Defines the interface that all baseline methods must implement.

Author: Anonymous
License: MIT
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Prediction:
    """Prediction output for a single sample."""
    index: int
    pred_R_m: float                    # Predicted curvature radius (meters)
    pred_center_x_px: float            # Predicted center x (pixels)
    pred_center_y_px: float            # Predicted center y (pixels)
    confidence: Optional[float] = None # Optional confidence score
    pred_ring_radii_px: Optional[List[float]] = None  # Optional T3 output (detected ring radii)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        d = {
            "index": self.index,
            "pred_R_m": self.pred_R_m,
            "pred_center_x_px": self.pred_center_x_px,
            "pred_center_y_px": self.pred_center_y_px,
        }
        if self.confidence is not None:
            d["confidence"] = self.confidence
        if self.pred_ring_radii_px is not None:
            d["pred_ring_radii_px"] = list(self.pred_ring_radii_px)
        return d


class BaselineMethod(ABC):
    """
    Abstract base class for benchmark baseline methods.
    
    All methods must implement:
    - predict_single(): Predict for a single image
    - name: Property returning the method name
    
    Optional overrides:
    - predict_batch(): Batch prediction (default: sequential single predictions)
    - fit(): Training/calibration (default: no-op for traditional methods)
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the method name for reporting."""
        pass
    
    @abstractmethod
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
        
        Args:
            image: Grayscale image (H, W), uint8 or uint16
            pixel_size_m: Physical pixel size in meters
            wavelength_m: Reference wavelength in meters
            refractive_index: Refractive index of the medium
            index: Sample index for output
        
        Returns:
            Prediction object with estimated R and center
        """
        pass
    
    def predict_batch(
        self,
        images: List[np.ndarray],
        pixel_sizes_m: List[float],
        wavelengths_m: List[float],
        refractive_indices: List[float],
        indices: Optional[List[int]] = None,
    ) -> List[Prediction]:
        """
        Predict for a batch of images.
        
        Default implementation: sequential single predictions.
        Override for GPU-accelerated batch processing.
        """
        if indices is None:
            indices = list(range(len(images)))
        
        predictions = []
        for i, (img, ps, wl, n) in enumerate(zip(
            images, pixel_sizes_m, wavelengths_m, refractive_indices
        )):
            pred = self.predict_single(
                image=img,
                pixel_size_m=ps,
                wavelength_m=wl,
                refractive_index=n,
                index=indices[i],
            )
            predictions.append(pred)
        
        return predictions
    
    def fit(
        self,
        train_dir: Path,
        val_dir: Optional[Path] = None,
        **kwargs
    ) -> None:
        """
        Train or calibrate the method.
        
        Default: no-op (for traditional methods).
        Override for learning-based methods.
        """
        pass
    
    def save(self, path: Path) -> None:
        """Save model/parameters to disk."""
        pass
    
    def load(self, path: Path) -> None:
        """Load model/parameters from disk."""
        pass

