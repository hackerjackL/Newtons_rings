"""
Core Newton's Rings simulation components.

Modules:
    simulator_base: Base simulator class and ImageSpec
    spectral: Spectral integration utilities
"""

from newton_rings.core.simulator_base import ImageSpec, NewtonRingsSimulator
from newton_rings.core.spectral import gaussian_spectrum_weights, spectral_grid

__all__ = [
    "ImageSpec",
    "NewtonRingsSimulator",
    "gaussian_spectrum_weights",
    "spectral_grid",
]
