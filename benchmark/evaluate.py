#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NewtonRingsBench Evaluation Script

Computes metrics for curvature radius regression (T1) and center localization (T2)
across splits and domains (light_mode, IID/OOD).

Usage:
    python benchmark/evaluate.py --dataset_dir out/dataset --pred_dir preds/
    python benchmark/evaluate.py --dataset_dir out/dataset --pred_file preds/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np


def _iter_jsonl(path: Path) -> Iterable[Dict]:
    """Iterate over lines in a JSONL file, yielding parsed JSON objects."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


@dataclass(frozen=True)
class GroundTruth:
    """Ground truth container for a single sample."""
    split: str
    index: int
    R_m: float           # Curvature radius (meters)
    x0_px: float         # Center x-coordinate (pixels)
    y0_px: float         # Center y-coordinate (pixels)
    light_mode: str      # Light source mode
    light_spectrum_id: str  # spectrum template id (or unknown)
    camera_mode: str     # gray / rgb
    camera_profile: str  # camera response profile id (or "none")
    camera_sensor: str   # none / bayer
    camera_cfa_pattern: str  # RGGB/BGGR/GRBG/GBRG/none
    policy: str          # iid / ood / unknown
    gt_ring_radii_px: Optional[List[float]]  # optional T3 GT (first K radii)


def _load_ground_truth(dataset_dir: Path, split: str) -> Dict[int, GroundTruth]:
    """Load ground truth from labels JSONL file."""
    labels_path = dataset_dir / "labels" / f"{split}.jsonl"
    result: Dict[int, GroundTruth] = {}
    
    for obj in _iter_jsonl(labels_path):
        sp = obj["sim_params"]
        # T3 GT ring radii (px): use the analytic list stored in labels
        rr = obj.get("ring_radii_px", {}) or {}
        rings = rr.get("rings", []) if isinstance(rr, dict) else []
        gt_radii = [float(x.get("r_px")) for x in rings if isinstance(x, dict) and "r_px" in x]
        # Spectrum id (v3): stored in sim_params.light_spectrum_meta
        ls = sp.get("light_spectrum_meta", {}) if isinstance(sp, dict) else {}
        if isinstance(ls, dict):
            spectrum_id = str(ls.get("spectrum_id", ls.get("spectrum", "unknown")))
        else:
            spectrum_id = "unknown"
        w = float(sp["image_width"])
        h = float(sp["image_height"])
        dx = float(sp.get("center_dx_px", 0.0))
        dy = float(sp.get("center_dy_px", 0.0))
        
        # Compute absolute center coordinates
        x0 = (w - 1) / 2.0 + dx
        y0 = (h - 1) / 2.0 + dy
        
        gt = GroundTruth(
            split=str(obj["split"]),
            index=int(obj["index"]),
            R_m=float(sp["curvature_radius_m"]),
            x0_px=float(x0),
            y0_px=float(y0),
            light_mode=str(sp.get("light_mode", "unknown")),
            light_spectrum_id=spectrum_id,
            camera_mode=str(sp.get("camera_mode", "gray")),
            camera_profile=str(sp.get("camera_rgb_profile", "none")),
            camera_sensor=str(sp.get("camera_sensor", "none")),
            camera_cfa_pattern=str(sp.get("camera_cfa_pattern", "none")),
            policy=str(obj.get("policy", "unknown")),
            gt_ring_radii_px=gt_radii,
        )
        result[gt.index] = gt
    
    return result


def _load_predictions_file(path: Path) -> Dict[int, Dict]:
    """Load predictions from a JSONL file."""
    result: Dict[int, Dict] = {}
    for obj in _iter_jsonl(path):
        idx = int(obj["index"])
        result[idx] = obj
    return result


def _load_predictions(
    dataset_dir: Path,
    pred_dir: Optional[Path],
    pred_file: Optional[Path],
    split: str
) -> Dict[int, Dict]:
    """Load predictions from either a single file or split-specific files."""
    if pred_file:
        return _load_predictions_file(pred_file)
    assert pred_dir is not None
    return _load_predictions_file(pred_dir / f"pred_{split}.jsonl")


def _compute_summary_stats(values: np.ndarray) -> Dict[str, float]:
    """Compute summary statistics for an array of values."""
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def _evaluate_group(
    ground_truths: List[GroundTruth],
    predictions: Dict[int, Dict]
) -> Dict:
    """
    Evaluate a group of samples.
    
    Returns metrics for:
    - R_rel_err: Relative error in curvature radius
    - center_px_err: Euclidean center localization error (pixels)
    """
    rel_errors = []
    center_errors = []
    ring_mae = []
    ring_count_pred = []
    ring_count_gt = []
    missing = 0
    
    for gt in ground_truths:
        pred = predictions.get(gt.index)
        if pred is None:
            missing += 1
            continue
        
        # Curvature radius relative error
        R_pred = float(pred["pred_R_m"])
        rel_err = abs(R_pred - gt.R_m) / max(gt.R_m, 1e-12)
        rel_errors.append(rel_err)
        
        # Center localization Euclidean error
        x_pred = float(pred["pred_center_x_px"])
        y_pred = float(pred["pred_center_y_px"])
        center_err = np.hypot(x_pred - gt.x0_px, y_pred - gt.y0_px)
        center_errors.append(center_err)

        # T3: ring radii sequence error (if provided)
        if "pred_ring_radii_px" in pred and gt.gt_ring_radii_px is not None:
            pr = pred.get("pred_ring_radii_px", None)
            if isinstance(pr, list) and pr and gt.gt_ring_radii_px:
                pred_r = np.array([float(x) for x in pr], dtype=np.float64)
                gt_r = np.array([float(x) for x in gt.gt_ring_radii_px], dtype=np.float64)
                k = int(min(pred_r.size, gt_r.size))
                if k > 0:
                    ring_mae.append(float(np.mean(np.abs(pred_r[:k] - gt_r[:k]))))
                    ring_count_pred.append(int(pred_r.size))
                    ring_count_gt.append(int(gt_r.size))
    
    out = {
        "missing": int(missing),
        "R_rel_err": _compute_summary_stats(np.array(rel_errors, dtype=np.float64)),
        "center_px_err": _compute_summary_stats(np.array(center_errors, dtype=np.float64)),
    }
    if ring_mae:
        out["ring_radii_px_mae"] = _compute_summary_stats(np.array(ring_mae, dtype=np.float64))
        out["ring_count_pred"] = _compute_summary_stats(np.array(ring_count_pred, dtype=np.float64))
        out["ring_count_gt"] = _compute_summary_stats(np.array(ring_count_gt, dtype=np.float64))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NewtonRingsBench Evaluation Script"
    )
    parser.add_argument(
        "--dataset_dir", type=str, required=True,
        help="Path to dataset directory containing labels/"
    )
    parser.add_argument(
        "--pred_dir", type=str, default=None,
        help="Directory containing pred_train.jsonl, pred_val.jsonl, pred_test.jsonl"
    )
    parser.add_argument(
        "--pred_file", type=str, default=None,
        help="Single predictions file (JSONL format, matched by index)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for evaluation report (JSON). If not specified, prints to stdout."
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    pred_dir = Path(args.pred_dir) if args.pred_dir else None
    pred_file = Path(args.pred_file) if args.pred_file else None

    # Prefer manifest.json if present (supports v3 named_splits)
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            splits = list((manifest.get("splits", {}) or {}).keys())
        except Exception:
            splits = ["train", "val", "test"]
    else:
        splits = ["train", "val", "test"]
    report = {
        "dataset_dir": str(dataset_dir).replace("\\", "/"),
        "splits": {}
    }

    for split in splits:
        labels_path = dataset_dir / "labels" / f"{split}.jsonl"
        if not labels_path.exists():
            continue
            
        gt_map = _load_ground_truth(dataset_dir, split)
        predictions = _load_predictions(dataset_dir, pred_dir, pred_file, split)
        ground_truths = list(gt_map.values())

        # Overall metrics for this split
        split_report = {
            "overall": _evaluate_group(ground_truths, predictions),
            "by_light_mode": {},
            "by_spectrum_id": {},
            "by_camera_mode": {},
            "by_camera_profile": {},
            "by_camera_sensor": {},
            "by_cfa_pattern": {},
            "by_policy": {},
        }

        # Group by light_mode
        by_light: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_light.setdefault(gt.light_mode, []).append(gt)
        for light_mode, gts in by_light.items():
            split_report["by_light_mode"][light_mode] = _evaluate_group(gts, predictions)

        # Group by spectrum_id (v3)
        by_spd: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_spd.setdefault(gt.light_spectrum_id, []).append(gt)
        for sid, gts in by_spd.items():
            split_report["by_spectrum_id"][sid] = _evaluate_group(gts, predictions)

        # Group by camera_mode
        by_cam_mode: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_cam_mode.setdefault(gt.camera_mode, []).append(gt)
        for cam_mode, gts in by_cam_mode.items():
            split_report["by_camera_mode"][cam_mode] = _evaluate_group(gts, predictions)

        # Group by camera_profile (meaningful mainly for RGB)
        by_cam_prof: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            key = gt.camera_profile if gt.camera_mode in ("rgb", "color", "colour") else "none"
            by_cam_prof.setdefault(key, []).append(gt)
        for prof, gts in by_cam_prof.items():
            split_report["by_camera_profile"][prof] = _evaluate_group(gts, predictions)

        # Group by camera_sensor
        by_sensor: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_sensor.setdefault(gt.camera_sensor, []).append(gt)
        for sname, gts in by_sensor.items():
            split_report["by_camera_sensor"][sname] = _evaluate_group(gts, predictions)

        # Group by CFA pattern (meaningful mainly for Bayer)
        by_pat: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            key = gt.camera_cfa_pattern if gt.camera_sensor in ("bayer", "cfa") else "none"
            by_pat.setdefault(key, []).append(gt)
        for pat, gts in by_pat.items():
            split_report["by_cfa_pattern"][pat] = _evaluate_group(gts, predictions)

        # Group by policy (iid/ood)
        by_policy: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_policy.setdefault(gt.policy, []).append(gt)
        for policy, gts in by_policy.items():
            split_report["by_policy"][policy] = _evaluate_group(gts, predictions)

        report["splits"][split] = split_report

    # Output report
    report_json = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(report_json, encoding="utf-8")
        print(f"Evaluation report saved to: {args.output}")
    else:
        print(report_json)


if __name__ == "__main__":
    main()
