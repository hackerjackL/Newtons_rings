"""
Physics-Informed Neural Network (PINN) Baselines

10 variants of PINN baselines that incorporate physical constraints.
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
from baselines.dl_framework import DLConfig, _create_model
from baselines.pinn_framework import create_pinn_model
from baselines.radial_fit import _to_gray01


@dataclass
class PINNBaseline(BaselineMethod):
    """
    Base class for Physics-Informed Neural Network baselines.
    
    All PINN baselines:
    1. Use neural network to extract features from images
    2. Incorporate physics loss during training (r² = mλR/n)
    3. Follow BaselineMethod protocol (only image + public constants)
    """
    
    model_name: str  # Backbone: "resnet18", "efficientnet_b0", "vit_base", etc.
    variant: str  # PINN variant: "standard", "hard_constraint", "fourier", etc.
    model_path: Optional[Path] = None
    input_size: tuple = (512, 512)
    device: str = "cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu"
    
    def __post_init__(self):
        if not HAS_TORCH:
            raise ImportError("PyTorch required for PINN baselines")
        
        self.model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Load trained PINN model."""
        if self.model_path and self.model_path.exists():
            checkpoint = torch.load(self.model_path, map_location=self.device)
            config = checkpoint.get("config", DLConfig(model_name=self.model_name))
            self.model = create_pinn_model(self.model_name, self.variant, self.input_size)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            self.model = self.model.to(self.device)
        else:
            # Use untrained model (for testing)
            self.model = create_pinn_model(self.model_name, self.variant, self.input_size)
            self.model.eval()
            self.model = self.model.to(self.device)
    
    @property
    def name(self) -> str:
        return f"PINN_{self.model_name}_{self.variant}"
    
    def predict_single(
        self,
        *,
        image: np.ndarray,
        pixel_size_m: float,
        wavelength_m: float,
        refractive_index: float,
        index: int,
    ) -> Prediction:
        """Predict using PINN model."""
        if self.model is None:
            raise RuntimeError(f"PINN model {self.model_name}_{self.variant} not loaded")
        
        # Preprocess image
        img = np.asarray(image)
        if img.ndim == 2:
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
            if hasattr(self.model, "forward") and "HybridPINN" in str(type(self.model)):
                # Hybrid PINN needs physical constants
                wavelength_t = torch.tensor([wavelength_m], device=self.device)
                refractive_t = torch.tensor([refractive_index], device=self.device)
                pixel_size_t = torch.tensor([pixel_size_m], device=self.device)
                pred_R, pred_center = self.model(
                    img_tensor,
                    wavelength_t, refractive_t, pixel_size_t
                )
            else:
                pred_R, pred_center = self.model(img_tensor)
            
            pred_R_m = float(pred_R[0, 0].cpu().item())
            pred_cx = float(pred_center[0, 0].cpu().item())
            pred_cy = float(pred_center[0, 1].cpu().item())
        
        # Clamp predictions
        pred_R_m = max(1e-6, pred_R_m)
        h, w = self.input_size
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


# Factory functions for 10 PINN variants

def StandardPINN(
    model_name: str = "resnet18",
    model_path: Optional[Path] = None,
) -> PINNBaseline:
    """Standard PINN: Base model with physics loss in training."""
    return PINNBaseline(
        model_name=model_name,
        variant="standard",
        model_path=model_path,
    )


def HardConstraintPINN(
    model_name: str = "resnet18",
    model_path: Optional[Path] = None,
) -> PINNBaseline:
    """Hard Constraint PINN: Enforces R > 0 via ReLU."""
    return PINNBaseline(
        model_name=model_name,
        variant="hard_constraint",
        model_path=model_path,
    )


def PhysicsInformedResNet(
    model_path: Optional[Path] = None,
    depth: int = 18,
) -> PINNBaseline:
    """Physics-Informed ResNet: ResNet backbone + physics loss."""
    return PINNBaseline(
        model_name=f"resnet{depth}",
        variant="standard",
        model_path=model_path,
    )


def PhysicsInformedEfficientNet(
    model_path: Optional[Path] = None,
    variant: str = "b0",
) -> PINNBaseline:
    """Physics-Informed EfficientNet: EfficientNet + physics loss."""
    return PINNBaseline(
        model_name=f"efficientnet_{variant}",
        variant="standard",
        model_path=model_path,
    )


def PhysicsInformedViT(
    model_path: Optional[Path] = None,
    variant: str = "base_patch16_224",
) -> PINNBaseline:
    """Physics-Informed Vision Transformer: ViT + physics loss."""
    return PINNBaseline(
        model_name=f"vit_{variant}",
        variant="standard",
        model_path=model_path,
    )


def FourierPINN(
    model_name: str = "resnet18",
    model_path: Optional[Path] = None,
) -> PINNBaseline:
    """Fourier-based PINN: FFT features + physics loss."""
    return PINNBaseline(
        model_name=model_name,
        variant="fourier",
        model_path=model_path,
    )


def RadialAwarePINN(
    model_name: str = "resnet18",
    model_path: Optional[Path] = None,
) -> PINNBaseline:
    """Radial-aware PINN: Explicit radial feature extraction."""
    return PINNBaseline(
        model_name=model_name,
        variant="radial_aware",
        model_path=model_path,
    )


def MultiScalePINN(
    model_name: str = "resnet18",
    model_path: Optional[Path] = None,
) -> PINNBaseline:
    """Multi-scale PINN: Multi-scale feature extraction."""
    return PINNBaseline(
        model_name=model_name,
        variant="multi_scale",
        model_path=model_path,
    )


def AttentionPINN(
    model_name: str = "resnet18",
    model_path: Optional[Path] = None,
) -> PINNBaseline:
    """Attention-based PINN: Self-attention mechanism."""
    return PINNBaseline(
        model_name=model_name,
        variant="attention",
        model_path=model_path,
    )


def HybridPINN(
    model_name: str = "resnet18",
    model_path: Optional[Path] = None,
) -> PINNBaseline:
    """Hybrid PINN: CNN features + physics solver fusion."""
    return PINNBaseline(
        model_name=model_name,
        variant="hybrid",
        model_path=model_path,
    )

