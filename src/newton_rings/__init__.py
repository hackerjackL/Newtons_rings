"""
Newton's Rings Simulation Package

A physics-grounded simulator for generating Newton's rings interference patterns
with configurable degradations for machine learning research.

Modules:
    simulator: Core interference simulation and rendering
    sampling: Parameter sampling (Sobol, random)
    io_utils: File I/O utilities
    config_utils: Configuration loading and merging
    label_builder: Label construction (domains, obs_meta)
    ring_radii: Ring radii computation (T1-T4 GT)
    imaging_utils: Grid, illumination, occlusion utilities
    psf: Point spread function (Gaussian, Airy)
    bayer: Bayer CFA and demosaicing
    noise_model: Camera noise simulation
    light_sources: Spectral power distributions
    camera_profiles: RGB camera response curves
    isp: Image signal processing pipeline
    sensor_fpn: Fixed pattern noise (PRNU/DSNU)
    sample_renderer: Single sample rendering
    dataset_generator: Dataset generation logic

Author: Anonymous
License: MIT
"""

from newton_rings.core import ImageSpec, NewtonRingsSimulator
from newton_rings.sampling import sample_params
from newton_rings.io_utils import ensure_dir, save_png_uint, append_jsonl, dump_yaml
from newton_rings.config_utils import (
    load_yaml,
    merge_cfg,
    get_split_policy,
    effective_params_cfg,
    effective_camera_cfg,
    effective_light_cfg,
    effective_optics_cfg,
    dataset_tracks,
    unflatten,
)
from newton_rings.label_builder import (
    domains_from_sim_params,
    obs_meta_from_sim_params,
    fft_log_spectrum_uint8,
)
from newton_rings.ring_radii import (
    compute_ring_radii_px,
    compute_ring_radii_px_axes,
    coherence_magnitude_by_order,
    count_rings_in_fov,
)
from newton_rings.imaging_utils import (
    safe_clip01,
    make_grid,
    apply_illumination,
    apply_occlusion,
    to_uint,
)
from newton_rings.psf import airy_kernel, apply_psf_blur
from newton_rings.bayer import bayer_mask, rgb_to_bayer_mosaic, demosaic_bilinear
from newton_rings.noise_model import apply_camera_noise, apply_sensor_physics_dn
from newton_rings.light_sources import build_spd, rebuild_spd_from_meta, SPD
from newton_rings.camera_profiles import (
    available_camera_profiles,
    get_camera_rgb_response,
    build_camera_response,
    CameraResponse,
)
from newton_rings.isp import ISPConfig, linear_rgb_to_srgb_uint8
from newton_rings.sensor_fpn import FPNPattern, make_fpn, apply_fpn
from newton_rings.rendering import (
    build_sample_params,
    enforce_constraints,
    render_one_sample,
)
from newton_rings.dataset_generator import generate_dataset_once_then_split

__version__ = "2.1.0"
__all__ = [
    # Version
    "__version__",
    # Core simulator
    "ImageSpec",
    "NewtonRingsSimulator",
    # Sampling
    "sample_params",
    # I/O
    "ensure_dir",
    "save_png_uint",
    "append_jsonl",
    "dump_yaml",
    # Config
    "load_yaml",
    "merge_cfg",
    "get_split_policy",
    "effective_params_cfg",
    "effective_camera_cfg",
    "effective_light_cfg",
    "effective_optics_cfg",
    "dataset_tracks",
    "unflatten",
    # Label building
    "domains_from_sim_params",
    "obs_meta_from_sim_params",
    "fft_log_spectrum_uint8",
    # Ring radii
    "compute_ring_radii_px",
    "compute_ring_radii_px_axes",
    "coherence_magnitude_by_order",
    "count_rings_in_fov",
    # Imaging utilities
    "safe_clip01",
    "make_grid",
    "apply_illumination",
    "apply_occlusion",
    "to_uint",
    # PSF
    "airy_kernel",
    "apply_psf_blur",
    # Bayer
    "bayer_mask",
    "rgb_to_bayer_mosaic",
    "demosaic_bilinear",
    # Noise
    "apply_camera_noise",
    "apply_sensor_physics_dn",
    # Light sources
    "build_spd",
    "rebuild_spd_from_meta",
    "SPD",
    # Camera
    "available_camera_profiles",
    "get_camera_rgb_response",
    "build_camera_response",
    "CameraResponse",
    # ISP
    "ISPConfig",
    "linear_rgb_to_srgb_uint8",
    # FPN
    "FPNPattern",
    "make_fpn",
    "apply_fpn",
    # Sample rendering
    "build_sample_params",
    "enforce_constraints",
    "render_one_sample",
    # Dataset generation
    "generate_dataset_once_then_split",
]
