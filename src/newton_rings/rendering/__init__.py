"""
Sample rendering components.

Modules:
    params_builder: Parameter construction from samples
    constraints: Physical constraint enforcement
    single_sample: Single sample rendering logic
    sequence: Sequence rendering logic
"""

from newton_rings.rendering.params_builder import build_sample_params
from newton_rings.rendering.constraints import enforce_constraints
from newton_rings.rendering.single_sample import render_one_sample
from newton_rings.rendering.sequence import render_sequence

__all__ = [
    "build_sample_params",
    "enforce_constraints",
    "render_one_sample",
    "render_sequence",
]
