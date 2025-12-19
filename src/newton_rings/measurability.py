"""
Measurability (observability) utilities for Newton's Rings benchmark.

Goal:
  Separate "geometrically present but practically unobservable" cases from
  normal measurable cases, in a scientifically defensible way.

We define an effective fringe visibility proxy per order m as:
  V_eff(m) = visibility * |coherence_integral(m)|

Where:
  - visibility: a catch-all non-coherence factor (surface roughness, polarization
    mismatch, stray light, alignment, etc.)
  - coherence_integral: bandwidth / spectral-shape induced wash-out computed by
    the same spectral integral as the simulator (see ring_radii.coherence_magnitude_by_order).

This module summarizes V_eff over rings_in_fov and assigns a discrete bin for
protocol stratification.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, List

import numpy as np


def _quantiles(x: np.ndarray) -> Dict[str, Optional[float]]:
    if x.size == 0:
        return {"p10": None, "p50": None, "p90": None, "min": None, "max": None, "mean": None}
    return {
        "p10": float(np.quantile(x, 0.10)),
        "p50": float(np.quantile(x, 0.50)),
        "p90": float(np.quantile(x, 0.90)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
    }


def measurability_bin_from_visibility_eff(p50: Optional[float]) -> str:
    """
    Map a robust visibility proxy (median V_eff over in-FOV rings) to a small
    number of stable bins for reporting.

    Thresholds are heuristic but physically motivated:
      - >= 0.25: clearly measurable fringes
      - >= 0.10: moderate contrast, measurable with robust methods
      - >= 0.03: weak, often failure-prone (should be reported separately)
      - <  0.03: effectively unmeasurable
    """
    if p50 is None or not np.isfinite(float(p50)):
        return "unknown"
    v = float(p50)
    if v >= 0.25:
        return "good"
    if v >= 0.10:
        return "medium"
    if v >= 0.03:
        return "weak"
    return "unmeasurable"


def summarize_fringe_measurability(
    fringe_gt: Dict[str, Any],
    coherence: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Summarize measurability from existing label components.

    Inputs:
      - fringe_gt: label['fringe_gt'] (must include rings_in_fov with 'm')
      - coherence: label['fringe_gt']['coherence'] (from coherence_magnitude_by_order),
                  can be None
    """
    rings_in_fov = fringe_gt.get("rings_in_fov", None)
    if not isinstance(rings_in_fov, list) or not rings_in_fov:
        return {"bin": "unknown", "n": 0, "visibility_eff": _quantiles(np.array([], dtype=np.float64))}

    per_order = None
    if isinstance(coherence, dict):
        per_order = coherence.get("per_order", None)
    if not isinstance(per_order, list) or not per_order:
        return {"bin": "unknown", "n": len(rings_in_fov), "visibility_eff": _quantiles(np.array([], dtype=np.float64))}

    # Build m -> visibility_eff map
    m2v: Dict[int, float] = {}
    for o in per_order:
        if not isinstance(o, dict):
            continue
        try:
            m = int(o.get("m", 0))
            ve = float(o.get("visibility_eff", np.nan))
        except Exception:
            continue
        if m > 0 and np.isfinite(ve):
            m2v[m] = float(np.clip(ve, 0.0, 1.0))

    v_list: List[float] = []
    for r in rings_in_fov:
        if not isinstance(r, dict):
            continue
        try:
            m = int(r.get("m", 0))
        except Exception:
            m = 0
        if m > 0 and m in m2v:
            v_list.append(float(m2v[m]))

    v_arr = np.array(v_list, dtype=np.float64)
    stats = _quantiles(v_arr)
    bin_name = measurability_bin_from_visibility_eff(stats["p50"])
    return {
        "bin": bin_name,
        "n": int(v_arr.size),
        "visibility_eff": stats,
        "definition": "V_eff(m)=visibility*|spectral_integral(m)|; summarized over rings_in_fov",
        "thresholds": {"good": 0.25, "medium": 0.10, "weak": 0.03},
    }

