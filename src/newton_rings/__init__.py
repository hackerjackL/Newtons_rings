"""
Newton's Rings Simulation Package

A physics-grounded simulator for generating Newton's rings interference patterns
with configurable degradations for machine learning research.

Modules:
    simulator: Core interference simulation and rendering
    sampling: Parameter sampling (Sobol, random)
    io_utils: File I/O utilities

Author: Anonymous
License: MIT
"""

from newton_rings.simulator import ImageSpec, NewtonRingsSimulator
from newton_rings.sampling import sample_params
from newton_rings.io_utils import ensure_dir, save_png_uint, append_jsonl, dump_yaml

__version__ = "1.0.0"
__all__ = [
    "ImageSpec",
    "NewtonRingsSimulator",
    "sample_params",
    "ensure_dir",
    "save_png_uint",
    "append_jsonl",
    "dump_yaml",
]
