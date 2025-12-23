from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol


@dataclass(frozen=True)
class Prediction:
    """
    Benchmark prediction record for a single sample.

    This aligns with benchmark/evaluate.py expectations:
      - pred_R_m
      - pred_center_x_px / pred_center_y_px
      - pred_ring_radii_px (optional; enables T3/T4)
      - t4_match_tol_px (optional; default 2.0 in evaluator)
    """

    index: int
    pred_R_m: float
    pred_center_x_px: float
    pred_center_y_px: float
    pred_ring_radii_px: Optional[List[float]] = None
    t4_match_tol_px: float = 2.0

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "index": int(self.index),
            "pred_R_m": float(self.pred_R_m),
            "pred_center_x_px": float(self.pred_center_x_px),
            "pred_center_y_px": float(self.pred_center_y_px),
            "t4_match_tol_px": float(self.t4_match_tol_px),
        }
        if self.pred_ring_radii_px is not None:
            d["pred_ring_radii_px"] = [float(x) for x in self.pred_ring_radii_px]
        return d


class BaselineMethod(Protocol):
    """Interface for baseline / probe methods."""

    @property
    def name(self) -> str: ...

    def predict_single(
        self,
        *,
        image: Any,
        pixel_size_m: float,
        wavelength_m: float,
        refractive_index: float,
        index: int,
    ) -> Prediction: ...


