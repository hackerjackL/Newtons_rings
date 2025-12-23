"""
Baselines / probe methods for NewtonRingsBench.

This package is intentionally lightweight and dependency-minimal so it can serve as:
- Paper-1: a small set of reproducible reference baselines
- Paper-2: a scalable "methods-as-probes" platform (traditional + ML + deep)
"""

from .base import BaselineMethod, Prediction
from .radial_fit import RadialFitBaseline
from .hough_circles import HoughCirclesBaseline
from .fft_analysis import FFTAnalysisBaseline
from .least_squares_fit import LeastSquaresFitBaseline

# Deep learning baselines (optional, requires PyTorch)
try:
    from .dl_baseline import (
        DLBaseline,
        ResNetBaseline,
        EfficientNetBaseline,
        ViTBaseline,
        ConvNeXtBaseline,
        RegNetBaseline,
        MobileNetBaseline,
        DenseNetBaseline,
        SwinBaseline,
        ResNeXtBaseline,
        CustomCNNBaseline,
    )
    HAS_DL = True
    DL_EXPORTS = [
        "DLBaseline",
        "ResNetBaseline",
        "EfficientNetBaseline",
        "ViTBaseline",
        "ConvNeXtBaseline",
        "RegNetBaseline",
        "MobileNetBaseline",
        "DenseNetBaseline",
        "SwinBaseline",
        "ResNeXtBaseline",
        "CustomCNNBaseline",
    ]
except ImportError:
    HAS_DL = False
    DL_EXPORTS = []

# Machine learning baselines (optional, requires scikit-learn)
try:
    from .ml_baseline import (
        MLBaseline,
        RandomForestBaseline,
        SVRBaseline,
        XGBoostBaseline,
        GradientBoostingBaseline,
        RidgeBaseline,
    )
    HAS_ML = True
    ML_EXPORTS = [
        "MLBaseline",
        "RandomForestBaseline",
        "SVRBaseline",
        "XGBoostBaseline",
        "GradientBoostingBaseline",
        "RidgeBaseline",
    ]
except ImportError:
    HAS_ML = False
    ML_EXPORTS = []

# Physics-Informed Neural Network baselines (optional, requires PyTorch)
try:
    from .pinn_baseline import (
        PINNBaseline,
        StandardPINN,
        HardConstraintPINN,
        PhysicsInformedResNet,
        PhysicsInformedEfficientNet,
        PhysicsInformedViT,
        FourierPINN,
        RadialAwarePINN,
        MultiScalePINN,
        AttentionPINN,
        HybridPINN,
    )
    HAS_PINN = True
    PINN_EXPORTS = [
        "PINNBaseline",
        "StandardPINN",
        "HardConstraintPINN",
        "PhysicsInformedResNet",
        "PhysicsInformedEfficientNet",
        "PhysicsInformedViT",
        "FourierPINN",
        "RadialAwarePINN",
        "MultiScalePINN",
        "AttentionPINN",
        "HybridPINN",
    ]
except ImportError:
    HAS_PINN = False
    PINN_EXPORTS = []

__all__ = [
    "BaselineMethod",
    "Prediction",
    "RadialFitBaseline",
    "HoughCirclesBaseline",
    "FFTAnalysisBaseline",
    "LeastSquaresFitBaseline",
] + DL_EXPORTS + ML_EXPORTS + PINN_EXPORTS


