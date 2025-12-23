"""
Deep Learning Baseline Base Class

Provides unified interface for deep learning baselines following BaselineMethod protocol.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.base import BaselineMethod, Prediction
from baselines.dl_framework import _create_model, DLConfig
from baselines.radial_fit import _to_gray01


@dataclass
class DLBaseline(BaselineMethod):
    """
    Base class for deep learning baselines.
    
    All DL baselines follow the protocol: only image + public constants as input.
    Models are trained separately and loaded for inference.
    """
    
    model_name: str
    model_path: Optional[Path] = None
    input_size: tuple = (512, 512)
    device: str = "cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu"
    
    def __post_init__(self):
        if not HAS_TORCH:
            raise ImportError("PyTorch required for deep learning baselines")
        
        self.model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load trained model."""
        if self.model_path and self.model_path.exists():
            checkpoint = torch.load(self.model_path, map_location=self.device)
            config = checkpoint.get("config", DLConfig(model_name=self.model_name))
            self.model = _create_model(self.model_name, self.input_size)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            self.model = self.model.to(self.device)
        else:
            # Use untrained model (for testing)
            self.model = _create_model(self.model_name, self.input_size)
            self.model.eval()
            self.model = self.model.to(self.device)
    
    @property
    def name(self) -> str:
        return self.model_name
    
    def predict_single(
        self,
        *,
        image: np.ndarray,
        pixel_size_m: float,
        wavelength_m: float,
        refractive_index: float,
        index: int,
    ) -> Prediction:
        """Predict using deep learning model."""
        if self.model is None:
            raise RuntimeError(f"Model {self.model_name} not loaded")
        
        # Preprocess image
        img = np.asarray(image)
        if img.ndim == 2:
            # Grayscale to RGB
            img = np.stack([img, img, img], axis=-1)
        elif img.ndim == 3 and img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        
        # Convert to PIL Image and resize
        from PIL import Image
        img_pil = Image.fromarray(img.astype(np.uint8))
        img_pil = img_pil.resize(self.input_size, Image.Resampling.LANCZOS)
        
        # Transform to tensor
        import torchvision.transforms as transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        img_tensor = transform(img_pil).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            pred_R, pred_center = self.model(img_tensor)
            pred_R_m = float(pred_R[0, 0].cpu().item())
            pred_cx = float(pred_center[0, 0].cpu().item())
            pred_cy = float(pred_center[0, 1].cpu().item())
        
        # Clamp predictions to reasonable ranges
        pred_R_m = max(1e-6, pred_R_m)  # R must be positive
        h, w = self.input_size
        pred_cx = max(0, min(w - 1, pred_cx))
        pred_cy = max(0, min(h - 1, pred_cy))
        
        return Prediction(
            index=int(index),
            pred_R_m=float(pred_R_m),
            pred_center_x_px=float(pred_cx),
            pred_center_y_px=float(pred_cy),
            pred_ring_radii_px=None,  # DL models don't predict ring radii by default
            t4_match_tol_px=2.0,
        )


# Factory functions for specific models
def ResNetBaseline(model_path: Optional[Path] = None, depth: int = 18) -> DLBaseline:
    """ResNet baseline (18, 34, 50, 101, 152)."""
    return DLBaseline(model_name=f"resnet{depth}", model_path=model_path)

def EfficientNetBaseline(model_path: Optional[Path] = None, variant: str = "b0") -> DLBaseline:
    """EfficientNet baseline."""
    return DLBaseline(model_name=f"efficientnet_{variant}", model_path=model_path)

def ViTBaseline(model_path: Optional[Path] = None, variant: str = "base_patch16_224") -> DLBaseline:
    """Vision Transformer baseline."""
    return DLBaseline(model_name=f"vit_{variant}", model_path=model_path)

def ConvNeXtBaseline(model_path: Optional[Path] = None, variant: str = "tiny") -> DLBaseline:
    """ConvNeXt baseline."""
    return DLBaseline(model_name=f"convnext_{variant}", model_path=model_path)

def RegNetBaseline(model_path: Optional[Path] = None, variant: str = "x_400mf") -> DLBaseline:
    """RegNet baseline."""
    return DLBaseline(model_name=f"regnet_{variant}", model_path=model_path)

def MobileNetBaseline(model_path: Optional[Path] = None, variant: str = "v3_small_100") -> DLBaseline:
    """MobileNet baseline."""
    return DLBaseline(model_name=f"mobilenetv3_{variant}", model_path=model_path)

def DenseNetBaseline(model_path: Optional[Path] = None, variant: str = "121") -> DLBaseline:
    """DenseNet baseline."""
    return DLBaseline(model_name=f"densenet{variant}", model_path=model_path)

def SwinBaseline(model_path: Optional[Path] = None, variant: str = "tiny_patch4_window7_224") -> DLBaseline:
    """Swin Transformer baseline."""
    return DLBaseline(model_name=f"swin_{variant}", model_path=model_path)

def ResNeXtBaseline(model_path: Optional[Path] = None, variant: str = "50_32x4d") -> DLBaseline:
    """ResNeXt baseline."""
    return DLBaseline(model_name=f"resnext{variant}", model_path=model_path)

def CustomCNNBaseline(model_path: Optional[Path] = None) -> DLBaseline:
    """Custom CNN baseline (simple architecture)."""
    # This would need a custom model definition
    # For now, use a simple ResNet18 as placeholder
    return DLBaseline(model_name="resnet18", model_path=model_path)

