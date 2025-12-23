#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Failure Case Visualization Tool (Publication-Grade)

Identifies and visualizes failure cases (high error samples):
- Failure case identification (high error samples)
- Failure case image montage (3x3 grids)
- Annotations (predicted vs ground truth)
- Domain-stratified failure analysis
- Failure analysis report

Design principles:
- Closed-loop: Input validation → Processing → Output → Verification
- Robustness: Error handling, missing data handling
- Publication-grade: Professional montages, detailed annotations

Usage:
    python tools/visualize_failures.py \
      --eval_result results/eval_radial_fit.json \
      --dataset_dir out/vis512_v4_publication_mini \
      --output_dir results/failures
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_VIS = True
except ImportError:
    HAS_VIS = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@dataclass
class FailureCase:
    """Container for a failure case."""
    index: int
    split: str
    image_path: str
    pred_R_m: float
    gt_R_m: float
    rel_error: float
    domain: str
    measurability: str
    center_error: Optional[float] = None


def _load_eval_result(file_path: Path) -> Dict[str, Any]:
    """Load evaluation result JSON with validation."""
    if not file_path.exists():
        raise FileNotFoundError(f"Evaluation result file not found: {file_path}")
    
    try:
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {file_path}: {e}")
    
    if not isinstance(data, dict):
        raise ValueError(f"Evaluation result must be a dict")
    
    return data


def _load_predictions(pred_dir: Path, split: str) -> Dict[int, Dict[str, Any]]:
    """Load predictions from JSONL file."""
    pred_file = pred_dir / f"pred_{split}.jsonl"
    if not pred_file.exists():
        return {}
    
    predictions = {}
    try:
        with pred_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                pred = json.loads(line)
                predictions[int(pred["index"])] = pred
    except Exception as e:
        print(f"  [WARN] Failed to load predictions from {pred_file}: {e}")
    
    return predictions


def _load_ground_truth(dataset_dir: Path, split: str, labels_dir: Optional[Path] = None) -> Dict[int, Dict[str, Any]]:
    """Load ground truth from labels JSONL."""
    labels_root = labels_dir if labels_dir else (dataset_dir / "labels")
    labels_file = labels_root / f"{split}.jsonl"
    
    if not labels_file.exists():
        return {}
    
    gt_data = {}
    try:
        with labels_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                gt_data[int(sample["index"])] = sample
    except Exception as e:
        print(f"  [WARN] Failed to load ground truth from {labels_file}: {e}")
    
    return gt_data


def _identify_failures(
    eval_data: Dict[str, Any],
    pred_dir: Path,
    dataset_dir: Path,
    labels_dir: Optional[Path],
    error_threshold: float = 0.1,
    max_failures_per_split: int = 9
) -> List[FailureCase]:
    """Identify failure cases from evaluation results."""
    failures = []
    
    splits = eval_data.get("splits", {})
    for split_name, split_data in splits.items():
        # Load predictions and ground truth for this split
        predictions = _load_predictions(pred_dir, split_name)
        gt_data = _load_ground_truth(dataset_dir, split_name, labels_dir)
        
        if not predictions or not gt_data:
            continue
        
        # Calculate errors for each sample
        sample_errors = []
        for idx, pred in predictions.items():
            if idx not in gt_data:
                continue
            
            gt = gt_data[idx]
            sim_params = gt.get("sim_params", {})
            gt_R = float(sim_params.get("curvature_radius_m", 0))
            pred_R = float(pred.get("pred_R_m", 0))
            
            if gt_R <= 0 or not np.isfinite(pred_R):
                continue
            
            rel_error = abs(pred_R - gt_R) / max(gt_R, 1e-10)
            
            # Get image path
            images = gt.get("images", {})
            image_path = images.get("srgb") or images.get("raw") or gt.get("image", "")
            if not image_path:
                continue
            
            # Get domain and measurability
            domains = gt.get("domains", {})
            domain = domains.get("light", {}).get("family_id", "unknown")
            meas = gt.get("fringe_gt", {}).get("measurability", {}).get("bin", "unknown")
            
            # Center error
            center_err = None
            if "pred_center_x_px" in pred and "pred_center_y_px" in pred:
                center_dx = float(sim_params.get("center_dx_px", 0))
                center_dy = float(sim_params.get("center_dy_px", 0))
                w = float(sim_params.get("image_width", 512))
                h = float(sim_params.get("image_height", 512))
                gt_cx = (w - 1) / 2.0 + center_dx
                gt_cy = (h - 1) / 2.0 + center_dy
                pred_cx = float(pred["pred_center_x_px"])
                pred_cy = float(pred["pred_center_y_px"])
                center_err = np.hypot(pred_cx - gt_cx, pred_cy - gt_cy)
            
            sample_errors.append({
                "index": idx,
                "split": split_name,
                "image_path": str(image_path),
                "pred_R_m": pred_R,
                "gt_R_m": gt_R,
                "rel_error": rel_error,
                "domain": domain,
                "measurability": meas,
                "center_error": center_err,
            })
        
        # Sort by error and take top failures
        sample_errors.sort(key=lambda x: x["rel_error"], reverse=True)
        top_failures = sample_errors[:max_failures_per_split]
        
        for err_data in top_failures:
            if err_data["rel_error"] >= error_threshold:
                failures.append(FailureCase(**err_data))
    
    # Sort all failures by error
    failures.sort(key=lambda x: x.rel_error, reverse=True)
    
    return failures


def _make_montage(
    image_paths: List[Path],
    annotations: List[str],
    output_path: Path,
    grid_size: Tuple[int, int] = (3, 3),
    image_size: Tuple[int, int] = (256, 256)
) -> None:
    """Create a montage of images with annotations."""
    if not image_paths:
        return
    
    n_images = min(len(image_paths), grid_size[0] * grid_size[1])
    
    # Create canvas
    canvas_width = grid_size[1] * image_size[0]
    canvas_height = grid_size[0] * (image_size[1] + 40)  # Extra space for annotations
    
    canvas = Image.new('RGB', (canvas_width, canvas_height), color='white')
    
    # Try to load a font
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        except:
            font = ImageFont.load_default()
    
    for i in range(n_images):
        row = i // grid_size[1]
        col = i % grid_size[1]
        
        x = col * image_size[0]
        y = row * (image_size[1] + 40)
        
        # Load and resize image
        try:
            img_path = Path(image_paths[i])
            if not img_path.exists():
                # Try relative to dataset directory
                continue
            
            img = Image.open(img_path)
            img = img.convert('RGB')
            img = img.resize(image_size, Image.Resampling.LANCZOS)
            
            # Paste image
            canvas.paste(img, (x, y))
            
            # Add annotation
            if i < len(annotations):
                draw = ImageDraw.Draw(canvas)
                annotation = annotations[i]
                # Draw background for text
                text_bbox = draw.textbbox((0, 0), annotation, font=font)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
                draw.rectangle(
                    [x, y + image_size[1], x + image_size[0], y + image_size[1] + text_height + 4],
                    fill='white',
                    outline='black',
                    width=1
                )
                # Draw text
                draw.text(
                    (x + (image_size[0] - text_width) // 2, y + image_size[1] + 2),
                    annotation,
                    fill='black',
                    font=font
                )
        except Exception as e:
            print(f"    [WARN] Failed to load image {image_paths[i]}: {e}")
            # Draw placeholder
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([x, y, x + image_size[0], y + image_size[1]], 
                          fill='gray', outline='black', width=2)
            draw.text((x + 10, y + 10), "Failed to load", fill='white', font=font)
    
    canvas.save(output_path)
    print(f"  [OK] Saved montage: {output_path.name}")


def _generate_failure_report(
    failures: List[FailureCase],
    output_path: Path
) -> None:
    """Generate failure analysis report."""
    report = {
        "summary": {
            "total_failures": len(failures),
            "avg_rel_error": float(np.mean([f.rel_error for f in failures])) if failures else 0.0,
            "max_rel_error": float(max([f.rel_error for f in failures])) if failures else 0.0,
        },
        "by_domain": {},
        "by_measurability": {},
        "by_split": {},
        "top_failures": [],
    }
    
    # Group by domain
    by_domain = {}
    for failure in failures:
        domain = failure.domain
        if domain not in by_domain:
            by_domain[domain] = []
        by_domain[domain].append(failure.rel_error)
    
    for domain, errors in by_domain.items():
        report["by_domain"][domain] = {
            "count": len(errors),
            "avg_error": float(np.mean(errors)),
            "max_error": float(max(errors)),
        }
    
    # Group by measurability
    by_meas = {}
    for failure in failures:
        meas = failure.measurability
        if meas not in by_meas:
            by_meas[meas] = []
        by_meas[meas].append(failure.rel_error)
    
    for meas, errors in by_meas.items():
        report["by_measurability"][meas] = {
            "count": len(errors),
            "avg_error": float(np.mean(errors)),
            "max_error": float(max(errors)),
        }
    
    # Group by split
    by_split = {}
    for failure in failures:
        split = failure.split
        if split not in by_split:
            by_split[split] = []
        by_split[split].append(failure.rel_error)
    
    for split, errors in by_split.items():
        report["by_split"][split] = {
            "count": len(errors),
            "avg_error": float(np.mean(errors)),
            "max_error": float(max(errors)),
        }
    
    # Top failures
    top_n = min(20, len(failures))
    report["top_failures"] = [
        {
            "index": f.index,
            "split": f.split,
            "rel_error": float(f.rel_error),
            "pred_R_m": float(f.pred_R_m),
            "gt_R_m": float(f.gt_R_m),
            "domain": f.domain,
            "measurability": f.measurability,
        }
        for f in failures[:top_n]
    ]
    
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"  [OK] Saved report: {output_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Failure Case Visualization Tool (Publication-Grade)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze failures from evaluation
  python tools/visualize_failures.py \\
    --eval_result results/eval_radial_fit.json \\
    --pred_dir runs/probes_srgb/preds/radial_fit \\
    --dataset_dir out/vis512_v4_publication_mini \\
    --output_dir results/failures

  # Customize error threshold
  python tools/visualize_failures.py \\
    --eval_result results/eval_radial_fit.json \\
    --pred_dir runs/probes_srgb/preds/radial_fit \\
    --dataset_dir out/vis512_v4_publication_mini \\
    --output_dir results/failures \\
    --error_threshold 0.2 \\
    --max_failures 27
        """
    )
    parser.add_argument(
        "--eval_result",
        type=str,
        required=True,
        help="Path to evaluation result JSON file"
    )
    parser.add_argument(
        "--pred_dir",
        type=str,
        required=True,
        help="Directory containing prediction JSONL files"
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Dataset directory containing images and labels"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for failure visualizations"
    )
    parser.add_argument(
        "--labels_dir",
        type=str,
        default=None,
        help="Optional labels directory (default: DATASET_DIR/labels)"
    )
    parser.add_argument(
        "--error_threshold",
        type=float,
        default=0.1,
        help="Relative error threshold for failure cases (default: 0.1)"
    )
    parser.add_argument(
        "--max_failures",
        type=int,
        default=9,
        help="Maximum failures per split for montage (default: 9)"
    )
    parser.add_argument(
        "--grid_size",
        type=int,
        nargs=2,
        default=[3, 3],
        help="Montage grid size (rows cols) (default: 3 3)"
    )
    
    args = parser.parse_args()
    
    # Input validation
    eval_path = Path(args.eval_result).resolve()
    pred_dir = Path(args.pred_dir).resolve()
    dataset_dir = Path(args.dataset_dir).resolve()
    labels_dir = Path(args.labels_dir).resolve() if args.labels_dir else None
    
    if not eval_path.exists():
        print(f"[ERROR] Evaluation result file not found: {eval_path}")
        sys.exit(1)
    
    if not pred_dir.exists():
        print(f"[ERROR] Prediction directory not found: {pred_dir}")
        sys.exit(1)
    
    if not dataset_dir.exists():
        print(f"[ERROR] Dataset directory not found: {dataset_dir}")
        sys.exit(1)
    
    # Load evaluation result
    print("[INFO] Loading evaluation result...")
    try:
        eval_data = _load_eval_result(eval_path)
        print(f"  [OK] Loaded: {eval_path}")
    except Exception as e:
        print(f"  [ERROR] Failed to load: {e}")
        sys.exit(1)
    
    # Identify failures
    print("[INFO] Identifying failure cases...")
    try:
        failures = _identify_failures(
            eval_data,
            pred_dir,
            dataset_dir,
            labels_dir,
            error_threshold=args.error_threshold,
            max_failures_per_split=args.max_failures
        )
        print(f"  [OK] Identified {len(failures)} failure cases")
    except Exception as e:
        print(f"  [ERROR] Failed to identify failures: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    if not failures:
        print("[WARN] No failure cases found. Try lowering --error_threshold")
        sys.exit(0)
    
    # Create output directory
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    print("[INFO] Generating failure visualizations...")
    
    # Group failures by split for montages
    by_split = {}
    for failure in failures:
        if failure.split not in by_split:
            by_split[failure.split] = []
        by_split[failure.split].append(failure)
    
    # Create montages per split
    grid_size = tuple(args.grid_size)
    for split_name, split_failures in by_split.items():
        if not split_failures:
            continue
        
        # Take top failures for this split
        top_failures = sorted(split_failures, key=lambda x: x.rel_error, reverse=True)[:grid_size[0] * grid_size[1]]
        
        image_paths = []
        annotations = []
        
        for failure in top_failures:
            # Resolve image path
            img_path = dataset_dir / failure.image_path
            if not img_path.exists():
                # Try alternative paths
                alt_paths = [
                    dataset_dir / "images_srgb" / failure.image_path,
                    dataset_dir / "images_raw" / failure.image_path,
                ]
                for alt_path in alt_paths:
                    if alt_path.exists():
                        img_path = alt_path
                        break
            
            image_paths.append(img_path)
            
            # Create annotation
            annotation = f"Idx:{failure.index}\n"
            annotation += f"Err:{failure.rel_error:.3f}\n"
            annotation += f"GT:{failure.gt_R_m:.4f}m\n"
            annotation += f"Pred:{failure.pred_R_m:.4f}m"
            annotations.append(annotation)
        
        if image_paths:
            montage_path = output_dir / f"failures_{split_name}.png"
            try:
                _make_montage(image_paths, annotations, montage_path, grid_size=grid_size)
            except Exception as e:
                print(f"  [ERROR] Failed to create montage for {split_name}: {e}")
    
    # Generate failure report
    report_path = output_dir / "failure_report.json"
    try:
        _generate_failure_report(failures, report_path)
    except Exception as e:
        print(f"  [ERROR] Failed to generate report: {e}")
    
    # Verification
    print("\n[INFO] Verification:")
    generated_files = list(output_dir.glob("*.png")) + [report_path]
    for f in generated_files:
        if f.exists() and f.stat().st_size > 0:
            print(f"  [OK] {f.name} ({f.stat().st_size} bytes)")
        else:
            print(f"  [WARN] {f.name} missing or empty")
    
    print(f"\n[DONE] Failure visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()

