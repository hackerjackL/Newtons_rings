"""
Camera simulation components.

Modules:
    profiles: RGB camera response curves
    bayer: Bayer CFA and demosaicing
    noise: Camera noise models
    isp: Image signal processing
    fpn: Fixed pattern noise
"""

from newton_rings.camera_profiles import (
    available_camera_profiles,
    get_camera_rgb_response,
    build_camera_response,
    CameraResponse,
)
from newton_rings.bayer import bayer_mask, rgb_to_bayer_mosaic, demosaic_bilinear
from newton_rings.noise_model import apply_camera_noise, apply_sensor_physics_dn
from newton_rings.isp import ISPConfig, linear_rgb_to_srgb_uint8
from newton_rings.sensor_fpn import FPNPattern, make_fpn, apply_fpn

__all__ = [
    # Profiles
    "available_camera_profiles",
    "get_camera_rgb_response",
    "build_camera_response",
    "CameraResponse",
    # Bayer
    "bayer_mask",
    "rgb_to_bayer_mosaic",
    "demosaic_bilinear",
    # Noise
    "apply_camera_noise",
    "apply_sensor_physics_dn",
    # ISP
    "ISPConfig",
    "linear_rgb_to_srgb_uint8",
    # FPN
    "FPNPattern",
    "make_fpn",
    "apply_fpn",
]
