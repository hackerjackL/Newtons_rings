"""
NewtonRingsBench Baseline Methods

This package contains implementations of baseline methods for the Newton's Rings
benchmark, including both traditional (non-learning) and deep learning approaches.

Traditional Methods:
    - RadialFitBaseline: Radial averaging + peak detection + r²-m fitting
    - HoughCircleBaseline: Hough circle transform for ring detection

Deep Learning Methods:
    - ResNetRegressor: ResNet backbone with regression head
    - UNetPhasePredictor: U-Net for phase/center map prediction

Author: Anonymous
License: MIT
"""

from baselines.radial_fit import RadialFitBaseline
from baselines.base import BaselineMethod

__all__ = [
    "BaselineMethod",
    "RadialFitBaseline",
]

