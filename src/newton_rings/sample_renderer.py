"""
Sample Rendering (Backward Compatibility Wrapper)

This module provides backward compatibility for imports.
The actual implementation has been moved to newton_rings.rendering.

Author: Anonymous
License: MIT
"""

from __future__ import annotations

# Import from refactored rendering module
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
