"""
Optical components.

Modules:
    light_sources: Spectral power distributions
    psf: Point spread functions
    imaging_utils: Imaging utilities (grid, illumination, occlusion)
"""

from newton_rings.light_sources import build_spd, rebuild_spd_from_meta, SPD
from newton_rings.psf import airy_kernel, apply_psf_blur
from newton_rings.imaging_utils import (
    safe_clip01,
    make_grid,
    apply_illumination,
    apply_occlusion,
    to_uint,
)

__all__ = [
    # Light sources
    "build_spd",
    "rebuild_spd_from_meta",
    "SPD",
    # PSF
    "airy_kernel",
    "apply_psf_blur",
    # Imaging utilities
    "safe_clip01",
    "make_grid",
    "apply_illumination",
    "apply_occlusion",
    "to_uint",
]
