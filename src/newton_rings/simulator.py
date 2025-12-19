"""
Newton's Rings Simulator (Backward Compatibility Wrapper)

This module provides backward compatibility for imports.
The actual implementation has been moved to newton_rings.core.

Author: Anonymous
License: MIT
"""

from __future__ import annotations

# Import from refactored core module
from newton_rings.core.simulator_base import ImageSpec, NewtonRingsSimulator
from newton_rings.core.spectral import gaussian_spectrum_weights as _gaussian_spectrum_weights
from newton_rings.core.spectral import spectral_grid as _spectral_grid

__all__ = [
    "ImageSpec",
    "NewtonRingsSimulator",
]

# Backward compatibility for private functions (if any external code uses them)
# Note: These are implementation details and should not be used externally
