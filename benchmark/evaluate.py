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
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


import sys

def _iter_jsonl(path: Path) -> Iterable[Dict]:
    """Iterate over lines in a JSONL file, yielding parsed JSON objects."""
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[Warning] Skipping malformed JSON line in {path}:{i} - {e}")
                continue


def _get_nested(d: Dict, keys: Tuple[str, ...], default: str = None) -> str:
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
    if cur is None:
        return default
    return str(cur)


@dataclass(frozen=True)
class GroundTruth:
    """Ground truth container for a single sample."""
    split: str
    index: int
    R_m: Optional[float]           # Curvature radius (meters) - Optional for real data
    x0_px: Optional[float]         # Center x-coordinate (pixels) - Optional for real data
    y0_px: Optional[float]         # Center y-coordinate (pixels) - Optional for real data
    light_mode: str      # Light source mode
    light_spectrum_id: str  # spectrum template id (or unknown)
    camera_mode: str     # gray / rgb
    camera_profile: str  # camera response profile id (or "none")
    camera_sensor: str   # none / bayer
    camera_cfa_pattern: str  # RGGB/BGGR/GRBG/GBRG/none
    policy: str          # iid / ood / unknown
    gt_ring_radii_px: Optional[List[float]]  # optional T3 GT (first K radii)
    gt_fringe_radii_px: Optional[List[float]]  # T4 GT: in-FOV ring radii (eq radii)
    view_protocol: str   # optional protocol view name
    view_track: str      # optional view track name (raw/srgb/image)
    domains: Dict        # v3 diagnosable domains (may be empty)
    domain_light_family: str
    domain_light_shape: str
    domain_light_bandwidth_bin: str
    domain_cam_profile: str
    domain_optics_psf_model: str
    domain_isp_tone_curve: str
    domain_sensor_instance: str
    domain_track: str
    measurability_bin: str
    is_real: bool = False # Flag for real-world data


def _load_ground_truth(dataset_dir: Path, split: str, labels_dir: Optional[Path] = None) -> Dict[int, GroundTruth]:
    """Load ground truth from labels JSONL file."""
    labels_root = labels_dir if labels_dir is not None else (dataset_dir / "labels")
    labels_path = labels_root / f"{split}.jsonl"
    result: Dict[int, GroundTruth] = {}
    
    for obj in _iter_jsonl(labels_path):
        sp = obj["sim_params"]
        # T3 GT ring radii (px): use the analytic list stored in labels
        rr = obj.get("ring_radii_px", {}) or {}
        rings = rr.get("rings", []) if isinstance(rr, dict) else []
        gt_radii = [float(x.get("r_px")) for x in rings if isinstance(x, dict) and "r_px" in x]

        # T4 GT: prefer fringe_gt.rings_in_fov (axis-aware) if present
        gt_fringe = None
        fringe = obj.get("fringe_gt", {}) or {}
        if isinstance(fringe, dict):
            rif = fringe.get("rings_in_fov", None)
            if isinstance(rif, list) and rif:
                rr2 = []
                for r in rif:
                    if isinstance(r, dict) and "r_eq_px" in r:
                        rr2.append(float(r["r_eq_px"]))
                if rr2:
                    gt_fringe = rr2
        # Spectrum id (v3): stored in sim_params.light_spectrum_meta
        ls = sp.get("light_spectrum_meta", {}) if isinstance(sp, dict) else {}
        if isinstance(ls, dict):
            spectrum_id = str(ls.get("spectrum_id", ls.get("spectrum", "unknown")))
        else:
            spectrum_id = "unknown"
        # Compute absolute center coordinates (Handle Missing)
        if "image_width" in sp and "image_height" in sp:
            w = float(sp["image_width"])
            h = float(sp["image_height"])
            dx = float(sp.get("center_dx_px", 0.0))
            dy = float(sp.get("center_dy_px", 0.0))
            x0 = (w - 1) / 2.0 + dx
            y0 = (h - 1) / 2.0 + dy
        elif "center_x_px" in obj and "center_y_px" in obj:
            x0 = float(obj["center_x_px"])
            y0 = float(obj["center_y_px"])
        else:
            x0 = None
            y0 = None
            
        # Handle Missing R_m
        if "curvature_radius_m" in sp:
            R_m = float(sp["curvature_radius_m"])
        elif "curvature_radius_m" in obj:
             R_m = float(obj["curvature_radius_m"])
        else:
             R_m = None
        
        view = obj.get("view", {}) or {}
        view_protocol = "none"
        view_track = "image"
        if isinstance(view, dict) and view:
            view_protocol = str(view.get("protocol", "none"))
            view_track = str(view.get("track", "image")).lower()

        domains = obj.get("domains", {}) or {}
        if not isinstance(domains, dict):
            domains = {}

        dom_light_family = _get_nested(domains, ("light", "family_id"), default="unknown")
        dom_light_shape = _get_nested(domains, ("light", "shape"), default="unknown")
        dom_light_bw = _get_nested(domains, ("light", "bandwidth_bin"), default="unknown")
        dom_cam_prof = _get_nested(domains, ("cam", "profile_id"), default=str(sp.get("camera_rgb_profile", "none")))
        dom_optics = _get_nested(domains, ("optics", "psf_model"), default=str(sp.get("psf_model", "unknown")))
        dom_isp = _get_nested(domains, ("isp", "tone_curve"), default=str((sp.get("isp_cfg", {}) or {}).get("tone_curve", "unknown")))
        dom_sensor_inst = _get_nested(domains, ("sensor", "instance_id"), default=str(sp.get("camera_instance_id", "none")))
        dom_track = _get_nested(domains, ("track",), default=view_track)

        # v3+: measurability stratification (visibility × coherence)
        meas = obj.get("fringe_gt", {}) or {}
        meas_bin = "unknown"
        if isinstance(meas, dict):
            mm = meas.get("measurability", None)
            if isinstance(mm, dict) and mm.get("bin") is not None:
                meas_bin = str(mm.get("bin"))
        
        is_real = bool(obj.get("is_real", False))

        gt = GroundTruth(
            split=sys.intern(str(obj["split"])),
            index=int(obj["index"]),
            R_m=R_m,
            x0_px=x0,
            y0_px=y0,
            light_mode=sys.intern(str(sp.get("light_mode", "unknown"))),
            light_spectrum_id=sys.intern(spectrum_id),
            camera_mode=sys.intern(str(sp.get("camera_mode", "gray"))),
            camera_profile=sys.intern(str(sp.get("camera_rgb_profile", "none"))),
            camera_sensor=sys.intern(str(sp.get("camera_sensor", "none"))),
            camera_cfa_pattern=sys.intern(str(sp.get("camera_cfa_pattern", "none"))),
            policy=sys.intern(str(obj.get("policy", "unknown"))),
            gt_ring_radii_px=gt_radii,
            gt_fringe_radii_px=gt_fringe,
            view_protocol=sys.intern(view_protocol),
            view_track=sys.intern(view_track),
            domains=domains,
            domain_light_family=sys.intern(dom_light_family),
            domain_light_shape=sys.intern(dom_light_shape),
            domain_light_bandwidth_bin=sys.intern(dom_light_bw),
            domain_cam_profile=sys.intern(dom_cam_prof),
            domain_optics_psf_model=sys.intern(dom_optics),
            domain_isp_tone_curve=sys.intern(dom_isp),
            domain_sensor_instance=sys.intern(dom_sensor_inst),
            domain_track=sys.intern(dom_track),
            measurability_bin=sys.intern(meas_bin),
            is_real=is_real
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


def _pred_field_uniques(predictions: Dict[int, Dict], keys: Tuple[str, ...]) -> Dict[str, List[str]]:
    """
    Collect unique string values for selected keys from prediction dicts.
    Used to surface protocol metadata (train_track/input_track/protocol) in reports.
    """
    out: Dict[str, List[str]] = {}
    for k in keys:
        vals = set()
        for p in predictions.values():
            if k in p and p[k] is not None:
                vals.add(str(p[k]))
        out[k] = sorted(vals)
    return out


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
    predictions: Dict[int, Dict],
    return_per_sample: bool = False
) -> Dict:
    """
    Evaluate a group of samples.
    
    Args:
        ground_truths: List of ground truth samples
        predictions: Dictionary mapping index to prediction dict
        return_per_sample: If True, also return per-sample error data
    
    Returns metrics for:
    - R_rel_err: Relative error in curvature radius
    - center_px_err: Euclidean center localization error (pixels)
    - per_sample_errors: (if return_per_sample=True) List of per-sample error dicts
    """
    rel_errors = []
    center_errors = []
    ring_mae = []
    ring_count_pred = []
    ring_count_gt = []
    # T4: fringe detection metrics (ring radii as a detection set)
    t4_prec = []
    t4_rec = []
    t4_f1 = []
    t4_mae_matched = []
    missing = 0
    per_sample_errors = []  # Store per-sample errors
    
    for gt in ground_truths:
        pred = predictions.get(gt.index)
        if pred is None:
            missing += 1
            continue
        
        # Curvature radius relative error
        if gt.R_m is not None:
            R_pred = float(pred["pred_R_m"])
            rel_err = abs(R_pred - gt.R_m) / max(gt.R_m, 1e-12)
            rel_errors.append(rel_err)
        else:
            R_pred = float(pred.get("pred_R_m", 0.0))
            rel_err = -1.0 # Unknown
        
        # Center localization Euclidean error
        if gt.x0_px is not None and gt.y0_px is not None:
            x_pred = float(pred["pred_center_x_px"])
            y_pred = float(pred["pred_center_y_px"])
            center_err = np.hypot(x_pred - gt.x0_px, y_pred - gt.y0_px)
            center_errors.append(center_err)
        else:
            x_pred = float(pred.get("pred_center_x_px", 0.0))
            y_pred = float(pred.get("pred_center_y_px", 0.0))
            center_err = -1.0
        
        # Store per-sample error data
        if return_per_sample:
            sample_error = {
                "index": int(gt.index),
                "R_rel_err": float(rel_err),
                "center_px_err": float(center_err),
                "pred_R_m": float(R_pred),
                "gt_R_m": float(gt.R_m) if gt.R_m is not None else None,
                "pred_center_x_px": float(x_pred),
                "pred_center_y_px": float(y_pred),
                "gt_center_x_px": float(gt.x0_px) if gt.x0_px is not None else None,
                "gt_center_y_px": float(gt.y0_px) if gt.y0_px is not None else None,
                "is_real": gt.is_real
            }

        # T3: ring radii sequence error (if provided)
        ring_mae_val = None
        if "pred_ring_radii_px" in pred and gt.gt_ring_radii_px is not None:
            pr = pred.get("pred_ring_radii_px", None)
            if isinstance(pr, list) and pr and gt.gt_ring_radii_px:
                pred_r = np.array([float(x) for x in pr], dtype=np.float64)
                gt_r = np.array([float(x) for x in gt.gt_ring_radii_px], dtype=np.float64)
                k = int(min(pred_r.size, gt_r.size))
                if k > 0:
                    ring_mae_val = float(np.mean(np.abs(pred_r[:k] - gt_r[:k])))
                    ring_mae.append(ring_mae_val)
                    ring_count_pred.append(int(pred_r.size))
                    ring_count_gt.append(int(gt_r.size))
                    if return_per_sample:
                        sample_error["ring_radii_px_mae"] = ring_mae_val
                        sample_error["ring_count_pred"] = int(pred_r.size)
                        sample_error["ring_count_gt"] = int(gt_r.size)

        # T4: fringe detection (Precision/Recall/F1) using in-FOV GT when available
        if "pred_ring_radii_px" in pred:
            pr = pred.get("pred_ring_radii_px", None)
            if isinstance(pr, list):
                pred_r = np.array([float(x) for x in pr], dtype=np.float64)
                gt_list = gt.gt_fringe_radii_px if gt.gt_fringe_radii_px is not None else gt.gt_ring_radii_px
                if gt_list is not None and isinstance(gt_list, list) and gt_list:
                    gt_r = np.array([float(x) for x in gt_list], dtype=np.float64)
                    pred_r = np.sort(pred_r)
                    gt_r = np.sort(gt_r)
                    tol = float(pred.get("t4_match_tol_px", 2.0))
                    i = 0
                    j = 0
                    tp = 0
                    abs_err = []
                    # two-pointer matching
                    while i < pred_r.size and j < gt_r.size:
                        d = float(pred_r[i] - gt_r[j])
                        if abs(d) <= tol:
                            tp += 1
                            abs_err.append(abs(d))
                            i += 1
                            j += 1
                        elif d < -tol:
                            i += 1
                        else:
                            j += 1
                    fp = int(pred_r.size) - int(tp)
                    fn = int(gt_r.size) - int(tp)
                    prec = float(tp / max(tp + fp, 1))
                    rec = float(tp / max(tp + fn, 1))
                    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-12))
                    t4_prec.append(prec)
                    t4_rec.append(rec)
                    t4_f1.append(f1)
                    if abs_err:
                        t4_mae_matched.append(float(np.mean(np.array(abs_err, dtype=np.float64))))
                    
                    if return_per_sample:
                        sample_error["t4_fringe_precision"] = float(prec)
                        sample_error["t4_fringe_recall"] = float(rec)
                        sample_error["t4_fringe_f1"] = float(f1)
                        if abs_err:
                            sample_error["t4_fringe_mae_matched_px"] = float(np.mean(np.array(abs_err, dtype=np.float64)))
            
            if return_per_sample:
                per_sample_errors.append(sample_error)
    
    out = {
        "missing": int(missing),
        "R_rel_err": _compute_summary_stats(np.array(rel_errors, dtype=np.float64)),
        "center_px_err": _compute_summary_stats(np.array(center_errors, dtype=np.float64)),
    }
    
    if return_per_sample:
        out["per_sample_errors"] = per_sample_errors
    if ring_mae:
        out["ring_radii_px_mae"] = _compute_summary_stats(np.array(ring_mae, dtype=np.float64))
        out["ring_count_pred"] = _compute_summary_stats(np.array(ring_count_pred, dtype=np.float64))
        out["ring_count_gt"] = _compute_summary_stats(np.array(ring_count_gt, dtype=np.float64))
    if t4_f1:
        out["t4_fringe_precision"] = _compute_summary_stats(np.array(t4_prec, dtype=np.float64))
        out["t4_fringe_recall"] = _compute_summary_stats(np.array(t4_rec, dtype=np.float64))
        out["t4_fringe_f1"] = _compute_summary_stats(np.array(t4_f1, dtype=np.float64))
    if t4_mae_matched:
        out["t4_fringe_mae_matched_px"] = _compute_summary_stats(np.array(t4_mae_matched, dtype=np.float64))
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
    parser.add_argument(
        "--labels_dir", type=str, default=None,
        help="Optional labels directory (default: DATASET_DIR/labels). Useful for protocol views."
    )
    parser.add_argument(
        "--save_per_sample_errors", type=str, default=None,
        help="Path to save per-sample errors JSONL file (e.g., errors_per_sample.jsonl). "
             "Enables bootstrap CI and statistical analysis with real data."
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    pred_dir = Path(args.pred_dir) if args.pred_dir else None
    pred_file = Path(args.pred_file) if args.pred_file else None
    labels_dir = Path(args.labels_dir) if args.labels_dir else None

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
        labels_root = labels_dir if labels_dir is not None else (dataset_dir / "labels")
        labels_path = labels_root / f"{split}.jsonl"
        if not labels_path.exists():
            continue
            
        gt_map = _load_ground_truth(dataset_dir, split, labels_dir=labels_dir)
        predictions = _load_predictions(dataset_dir, pred_dir, pred_file, split)
        ground_truths = list(gt_map.values())

        # Check if we need to save per-sample errors
        save_per_sample = args.save_per_sample_errors is not None
        all_per_sample_errors = []  # Collect all per-sample errors across splits

        # Overall metrics for this split
        overall_result = _evaluate_group(ground_truths, predictions, return_per_sample=save_per_sample)
        if save_per_sample and "per_sample_errors" in overall_result:
            for err in overall_result["per_sample_errors"]:
                err["split"] = split
                # Add domain information
                gt = gt_map.get(err["index"])
                if gt:
                    err["domain_light_family"] = gt.domain_light_family
                    err["domain_light_shape"] = gt.domain_light_shape
                    err["domain_light_bandwidth_bin"] = gt.domain_light_bandwidth_bin
                    err["domain_cam_profile"] = gt.domain_cam_profile
                    err["domain_optics_psf_model"] = gt.domain_optics_psf_model
                    err["domain_isp_tone_curve"] = gt.domain_isp_tone_curve
                    err["domain_sensor_instance"] = gt.domain_sensor_instance
                    err["domain_track"] = gt.domain_track
                    err["measurability_bin"] = gt.measurability_bin
                    err["policy"] = gt.policy
                all_per_sample_errors.extend(overall_result["per_sample_errors"])
            # Remove per_sample_errors from overall result (keep only summary stats)
            overall_result = {k: v for k, v in overall_result.items() if k != "per_sample_errors"}
        
        split_report = {
            "pred_metadata": _pred_field_uniques(predictions, keys=("protocol", "train_track", "input_track")),
            "overall": overall_result,
            "by_light_mode": {},
            "by_spectrum_id": {},
            "by_camera_mode": {},
            "by_camera_profile": {},
            "by_camera_sensor": {},
            "by_cfa_pattern": {},
            "by_policy": {},
            "by_view_protocol": {},
            "by_view_track": {},
            # v3 diagnosable domains (may be empty on legacy datasets)
            "by_domain_light_family": {},
            "by_domain_light_shape": {},
            "by_domain_light_bandwidth_bin": {},
            "by_domain_cam_profile": {},
            "by_domain_optics_psf_model": {},
            "by_domain_isp_tone_curve": {},
            "by_domain_sensor_instance": {},
            "by_domain_track": {},
            "by_measurability_bin": {},
        }

        # Group by light_mode
        by_light: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_light.setdefault(gt.light_mode, []).append(gt)
        for light_mode, gts in by_light.items():
            split_report["by_light_mode"][light_mode] = _evaluate_group(gts, predictions, return_per_sample=False)

        # Group by spectrum_id (v3)
        by_spd: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_spd.setdefault(gt.light_spectrum_id, []).append(gt)
        for sid, gts in by_spd.items():
            split_report["by_spectrum_id"][sid] = _evaluate_group(gts, predictions, return_per_sample=False)

        # Group by camera_mode
        by_cam_mode: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_cam_mode.setdefault(gt.camera_mode, []).append(gt)
        for cam_mode, gts in by_cam_mode.items():
            split_report["by_camera_mode"][cam_mode] = _evaluate_group(gts, predictions, return_per_sample=False)

        # Group by camera_profile (meaningful mainly for RGB)
        by_cam_prof: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            key = gt.camera_profile if gt.camera_mode in ("rgb", "color", "colour") else "none"
            by_cam_prof.setdefault(key, []).append(gt)
        for prof, gts in by_cam_prof.items():
            split_report["by_camera_profile"][prof] = _evaluate_group(gts, predictions, return_per_sample=False)

        # Group by camera_sensor
        by_sensor: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_sensor.setdefault(gt.camera_sensor, []).append(gt)
        for sname, gts in by_sensor.items():
            split_report["by_camera_sensor"][sname] = _evaluate_group(gts, predictions, return_per_sample=False)

        # Group by CFA pattern (meaningful mainly for Bayer)
        by_pat: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            key = gt.camera_cfa_pattern if gt.camera_sensor in ("bayer", "cfa") else "none"
            by_pat.setdefault(key, []).append(gt)
        for pat, gts in by_pat.items():
            split_report["by_cfa_pattern"][pat] = _evaluate_group(gts, predictions, return_per_sample=False)

        # Group by policy (iid/ood)
        by_policy: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_policy.setdefault(gt.policy, []).append(gt)
        for policy, gts in by_policy.items():
            split_report["by_policy"][policy] = _evaluate_group(gts, predictions, return_per_sample=False)

        # Group by view protocol
        by_vp: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_vp.setdefault(gt.view_protocol, []).append(gt)
        for vp, gts in by_vp.items():
            split_report["by_view_protocol"][vp] = _evaluate_group(gts, predictions, return_per_sample=False)

        # Group by view track
        by_vt: Dict[str, List[GroundTruth]] = {}
        for gt in ground_truths:
            by_vt.setdefault(gt.view_track, []).append(gt)
        for vt, gts in by_vt.items():
            split_report["by_view_track"][vt] = _evaluate_group(gts, predictions, return_per_sample=False)

        # v3: Group by domains.* (if present)
        def _group_and_eval(key_fn, out_key: str) -> None:
            groups2: Dict[str, List[GroundTruth]] = {}
            for gt in ground_truths:
                k = str(key_fn(gt) or "unknown")
                groups2.setdefault(k, []).append(gt)
            for k, gts in groups2.items():
                split_report[out_key][k] = _evaluate_group(gts, predictions, return_per_sample=False)

        _group_and_eval(lambda gt: gt.domain_light_family, "by_domain_light_family")
        _group_and_eval(lambda gt: gt.domain_light_shape, "by_domain_light_shape")
        _group_and_eval(lambda gt: gt.domain_light_bandwidth_bin, "by_domain_light_bandwidth_bin")
        _group_and_eval(lambda gt: gt.domain_cam_profile, "by_domain_cam_profile")
        _group_and_eval(lambda gt: gt.domain_optics_psf_model, "by_domain_optics_psf_model")
        _group_and_eval(lambda gt: gt.domain_isp_tone_curve, "by_domain_isp_tone_curve")
        _group_and_eval(lambda gt: gt.domain_sensor_instance, "by_domain_sensor_instance")
        _group_and_eval(lambda gt: gt.domain_track, "by_domain_track")
        _group_and_eval(lambda gt: gt.measurability_bin, "by_measurability_bin")
        
        # Real-World Split
        real_gts = [gt for gt in ground_truths if gt.is_real]
        if real_gts:
            split_report["by_real_world"] = _evaluate_group(real_gts, predictions, return_per_sample=False)

        report["splits"][split] = split_report

    # Save per-sample errors if requested
    if save_per_sample and all_per_sample_errors:
        per_sample_path = Path(args.save_per_sample_errors)
        per_sample_path.parent.mkdir(parents=True, exist_ok=True)
        with per_sample_path.open("w", encoding="utf-8") as f:
            for err in all_per_sample_errors:
                f.write(json.dumps(err, ensure_ascii=False) + "\n")
        print(f"Per-sample errors saved to: {per_sample_path} ({len(all_per_sample_errors)} samples)")

    # Output report
    report_json = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(report_json, encoding="utf-8")
        print(f"Evaluation report saved to: {args.output}")
    else:
        print(report_json)


if __name__ == "__main__":
    main()
