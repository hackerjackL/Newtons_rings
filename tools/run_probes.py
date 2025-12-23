#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run "methods-as-probes" on NewtonRingsBench datasets.

Design goals (paper-grade, rigorous, scalable):
- Multi-method: a comma-separated list of probe methods
- Multi-split: reads split list from manifest.json when available
- Track/view support: can run on dataset labels/ or on a protocol view labels dir
- Output is benchmark-compatible pred_<split>.jsonl per method

Example:
  python tools/run_probes.py \
    --dataset_dir out/vis512_v4_publication \
    --methods radial_fit \
    --track srgb \
    --out_dir runs/probes_srgb
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image
try:
    from tqdm import tqdm  # type: ignore
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):  # type: ignore
        return x


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.base import BaselineMethod, Prediction
from baselines.radial_fit import RadialFitBaseline
from baselines.hough_circles import HoughCirclesBaseline
from baselines.fft_analysis import FFTAnalysisBaseline
from baselines.least_squares_fit import LeastSquaresFitBaseline

# Deep learning baselines (optional)
try:
    from baselines.dl_baseline import (
        ResNetBaseline,
        EfficientNetBaseline,
        ViTBaseline,
        ConvNeXtBaseline,
        RegNetBaseline,
        MobileNetBaseline,
        DenseNetBaseline,
        SwinBaseline,
        ResNeXtBaseline,
        CustomCNNBaseline,
    )
    HAS_DL = True
except ImportError:
    HAS_DL = False

# Machine learning baselines (optional)
try:
    from baselines.ml_baseline import (
        RandomForestBaseline,
        SVRBaseline,
        XGBoostBaseline,
        GradientBoostingBaseline,
        RidgeBaseline,
    )
    HAS_ML = True
except ImportError:
    HAS_ML = False

# Physics-Informed Neural Network baselines (optional)
try:
    from baselines.pinn_baseline import (
        StandardPINN,
        HardConstraintPINN,
        PhysicsInformedResNet,
        PhysicsInformedEfficientNet,
        PhysicsInformedViT,
        FourierPINN,
        RadialAwarePINN,
        MultiScalePINN,
        AttentionPINN,
        HybridPINN,
    )
    HAS_PINN = True
except ImportError:
    HAS_PINN = False


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _load_manifest_splits(dataset_dir: Path) -> List[str]:
    mp = dataset_dir / "manifest.json"
    if mp.exists():
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            splits = list((m.get("splits", {}) or {}).keys())
            return [str(x) for x in splits]
        except Exception:
            pass
    labels = dataset_dir / "labels"
    if labels.exists():
        return sorted([p.stem for p in labels.glob("*.jsonl")])
    return []


def _pick_image_rel(obj: Dict[str, Any], track: str) -> str:
    tr = str(track).lower()
    if tr == "image":
        return str(obj.get("image", ""))
    imgs = obj.get("images", {}) or {}
    if isinstance(imgs, dict) and imgs.get(tr):
        return str(imgs[tr])
    return str(obj.get("image", ""))


def _get_method(name: str, args: argparse.Namespace) -> BaselineMethod:
    n = str(name).lower().strip()
    if n == "radial_fit":
        return RadialFitBaseline(
            r_min=int(args.r_min),
            r_max=int(args.r_max),
            k_fit=int(args.k_fit),
            center_search=not bool(args.no_center_search),
        )
    elif n == "hough_circles":
        return HoughCirclesBaseline(
            min_radius=int(getattr(args, "hough_min_radius", args.r_min)),
            max_radius=int(getattr(args, "hough_max_radius", args.r_max)),
            param1=float(getattr(args, "hough_param1", 50.0)),
            param2=float(getattr(args, "hough_param2", 30.0)),
            min_distance=int(getattr(args, "hough_min_distance", 10)),
            k_fit=int(args.k_fit),
        )
    elif n == "fft_analysis":
        return FFTAnalysisBaseline(
            r_min=int(args.r_min),
            r_max=int(args.r_max),
            k_fit=int(args.k_fit),
            center_search=not bool(args.no_center_search),
            center_search_max_abs_px=int(getattr(args, "center_search_max_abs_px", 24)),
            center_search_step_px=int(getattr(args, "center_search_step_px", 2)),
            spectrum_prominence=float(getattr(args, "fft_prominence", 0.1)),
        )
    elif n == "least_squares_fit":
        return LeastSquaresFitBaseline(
            r_min=int(args.r_min),
            r_max=int(args.r_max),
            center_search=not bool(args.no_center_search),
            center_search_max_abs_px=int(getattr(args, "center_search_max_abs_px", 24)),
            center_search_step_px=int(getattr(args, "center_search_step_px", 2)),
            k_fit=int(args.k_fit),
            use_all_rings=bool(getattr(args, "lsq_use_all_rings", True)),
        )
    # Deep learning baselines
    elif HAS_DL:
        # ResNet family (resnet18, resnet34, resnet50, resnet101, resnet152)
        if n.startswith("resnet"):
            depth = int(n.replace("resnet", "")) if n.replace("resnet", "").isdigit() else 18
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"resnet{depth}_best.pth"
            return ResNetBaseline(model_path=model_path, depth=depth)
        # EfficientNet
        elif n.startswith("efficientnet"):
            variant = n.replace("efficientnet", "b0") if n == "efficientnet" else n.replace("efficientnet_", "")
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"efficientnet_{variant}_best.pth"
            return EfficientNetBaseline(model_path=model_path, variant=variant)
        # Vision Transformer
        elif n.startswith("vit"):
            variant = n.replace("vit", "base_patch16_224") if n == "vit" else n.replace("vit_", "")
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"vit_{variant}_best.pth"
            return ViTBaseline(model_path=model_path, variant=variant)
        # ConvNeXt
        elif n.startswith("convnext"):
            variant = n.replace("convnext", "tiny") if n == "convnext" else n.replace("convnext_", "")
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"convnext_{variant}_best.pth"
            return ConvNeXtBaseline(model_path=model_path, variant=variant)
        # RegNet
        elif n.startswith("regnet"):
            variant = n.replace("regnet", "x_400mf") if n == "regnet" else n.replace("regnet_", "")
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"regnet_{variant}_best.pth"
            return RegNetBaseline(model_path=model_path, variant=variant)
        # MobileNet
        elif n.startswith("mobilenet"):
            variant = n.replace("mobilenet", "v3_small_100") if n == "mobilenet" else n.replace("mobilenet_", "")
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"mobilenetv3_{variant}_best.pth"
            return MobileNetBaseline(model_path=model_path, variant=variant)
        # DenseNet
        elif n.startswith("densenet"):
            variant = n.replace("densenet", "121") if n == "densenet" else n.replace("densenet", "")
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"densenet{variant}_best.pth"
            return DenseNetBaseline(model_path=model_path, variant=variant)
        # Swin Transformer
        elif n.startswith("swin"):
            variant = n.replace("swin", "tiny_patch4_window7_224") if n == "swin" else n.replace("swin_", "")
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"swin_{variant}_best.pth"
            return SwinBaseline(model_path=model_path, variant=variant)
        # ResNeXt
        elif n.startswith("resnext"):
            variant = n.replace("resnext", "50_32x4d") if n == "resnext" else n.replace("resnext", "")
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"resnext{variant}_best.pth"
            return ResNeXtBaseline(model_path=model_path, variant=variant)
        # Custom CNN
        elif n == "custom_cnn":
            model_path = getattr(args, "dl_model_path", None)
            if model_path:
                model_path = Path(model_path) / "custom_cnn_best.pth"
            return CustomCNNBaseline(model_path=model_path)
    
    # Machine learning baselines
    if HAS_ML:
        if n == "random_forest" or n == "rf":
            model_path = getattr(args, "ml_model_path", None)
            if model_path:
                model_path = Path(model_path) / "random_forest_model.pkl"
            return RandomForestBaseline(model_path=model_path)
        elif n == "svr":
            model_path = getattr(args, "ml_model_path", None)
            if model_path:
                model_path = Path(model_path) / "svr_model.pkl"
            return SVRBaseline(model_path=model_path)
        elif n == "xgboost" or n == "xgb":
            model_path = getattr(args, "ml_model_path", None)
            if model_path:
                model_path = Path(model_path) / "xgboost_model.pkl"
            return XGBoostBaseline(model_path=model_path)
        elif n == "gradient_boosting" or n == "gb":
            model_path = getattr(args, "ml_model_path", None)
            if model_path:
                model_path = Path(model_path) / "gradient_boosting_model.pkl"
            return GradientBoostingBaseline(model_path=model_path)
        elif n == "ridge":
            model_path = getattr(args, "ml_model_path", None)
            if model_path:
                model_path = Path(model_path) / "ridge_model.pkl"
            return RidgeBaseline(model_path=model_path)
    
    # Physics-Informed Neural Network baselines
    if HAS_PINN:
        if n == "pinn_standard" or n == "pinn":
            model_name = getattr(args, "pinn_backbone", "resnet18")
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_{model_name}_standard_best.pth"
            return StandardPINN(model_name=model_name, model_path=model_path)
        elif n == "pinn_hard_constraint":
            model_name = getattr(args, "pinn_backbone", "resnet18")
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_{model_name}_hard_constraint_best.pth"
            return HardConstraintPINN(model_name=model_name, model_path=model_path)
        elif n == "pinn_resnet" or n.startswith("pinn_resnet"):
            depth = int(n.replace("pinn_resnet", "")) if n.replace("pinn_resnet", "").isdigit() else 18
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_resnet{depth}_standard_best.pth"
            return PhysicsInformedResNet(model_path=model_path, depth=depth)
        elif n == "pinn_efficientnet" or n.startswith("pinn_efficientnet"):
            variant = n.replace("pinn_efficientnet", "b0") if n == "pinn_efficientnet" else n.replace("pinn_efficientnet_", "")
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_efficientnet_{variant}_standard_best.pth"
            return PhysicsInformedEfficientNet(model_path=model_path, variant=variant)
        elif n == "pinn_vit" or n.startswith("pinn_vit"):
            variant = n.replace("pinn_vit", "base_patch16_224") if n == "pinn_vit" else n.replace("pinn_vit_", "")
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_vit_{variant}_standard_best.pth"
            return PhysicsInformedViT(model_path=model_path, variant=variant)
        elif n == "pinn_fourier":
            model_name = getattr(args, "pinn_backbone", "resnet18")
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_{model_name}_fourier_best.pth"
            return FourierPINN(model_name=model_name, model_path=model_path)
        elif n == "pinn_radial":
            model_name = getattr(args, "pinn_backbone", "resnet18")
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_{model_name}_radial_aware_best.pth"
            return RadialAwarePINN(model_name=model_name, model_path=model_path)
        elif n == "pinn_multiscale":
            model_name = getattr(args, "pinn_backbone", "resnet18")
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_{model_name}_multi_scale_best.pth"
            return MultiScalePINN(model_name=model_name, model_path=model_path)
        elif n == "pinn_attention":
            model_name = getattr(args, "pinn_backbone", "resnet18")
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_{model_name}_attention_best.pth"
            return AttentionPINN(model_name=model_name, model_path=model_path)
        elif n == "pinn_hybrid":
            model_name = getattr(args, "pinn_backbone", "resnet18")
            model_path = getattr(args, "pinn_model_path", None)
            if model_path:
                model_path = Path(model_path) / f"pinn_{model_name}_hybrid_best.pth"
            return HybridPINN(model_name=model_name, model_path=model_path)
    
    raise ValueError(f"Unknown method: {name}. For DL/ML/PINN methods, ensure required packages are installed.")


def _write_pred_jsonl(
    path: Path,
    preds: List[Prediction],
    *,
    split: str,
    input_track: str,
    protocol: Optional[str],
    train_track: Optional[str],
    method_name: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in preds:
            d = p.to_dict()
            d["split"] = str(split)
            d["input_track"] = str(input_track).lower()
            d["method"] = str(method_name)
            if protocol is not None:
                d["protocol"] = str(protocol)
            if train_track is not None:
                d["train_track"] = str(train_track).lower()
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def run_method_on_split(
    method: BaselineMethod,
    *,
    dataset_dir: Path,
    labels_dir: Path,
    split: str,
    track: str,
    max_items: int,
) -> List[Prediction]:
    labels_path = labels_dir / f"{split}.jsonl"
    if not labels_path.exists():
        return []
    out: List[Prediction] = []
    n = 0
    for obj in tqdm(_iter_jsonl(labels_path), desc=f"{method.name}:{split}:{track}"):
        if max_items > 0 and n >= int(max_items):
            break
        sp = obj["sim_params"]
        img_rel = _pick_image_rel(obj, track=track)
        img_path = dataset_dir / img_rel
        if not img_path.exists():
            continue
        image = np.array(Image.open(img_path))
        pred = method.predict_single(
            image=image,
            pixel_size_m=float(sp.get("pixel_size_m", 1e-5)),
            wavelength_m=float(sp.get("wavelength_m", 5.5e-7)),
            refractive_index=float(sp.get("refractive_index", 1.0)),
            index=int(obj["index"]),
        )
        out.append(pred)
        n += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run multiple probe methods on NewtonRingsBench datasets.")
    ap.add_argument("--dataset_dir", type=str, required=True)
    ap.add_argument("--methods", type=str, default="radial_fit", help="Comma-separated method names.")
    ap.add_argument("--track", type=str, default="srgb", choices=["image", "srgb", "raw", "fft"])
    ap.add_argument("--labels_dir", type=str, default=None, help="Optional labels dir (e.g., DATASET/views/<name>/labels).")
    ap.add_argument("--out_dir", type=str, default="runs/probes", help="Output root for predictions.")
    ap.add_argument("--splits", type=str, default=None, help="Optional comma-separated splits; default from manifest.json.")
    ap.add_argument("--max_items", type=int, default=0, help="Optional limit per split (0 = no limit).")
    ap.add_argument("--protocol", type=str, default=None, help="Embed protocol name in pred files (for reporting).")
    ap.add_argument("--train_track", type=str, default=None, choices=["image", "srgb", "raw", "fft"])

    # radial_fit params (shared defaults)
    ap.add_argument("--r_min", type=int, default=12)
    ap.add_argument("--r_max", type=int, default=240)
    ap.add_argument("--k_fit", type=int, default=15)
    ap.add_argument("--no_center_search", action="store_true")
    
    # Deep learning params
    ap.add_argument("--dl_model_path", type=str, default=None,
                   help="Path to directory containing trained DL models (for DL methods)")

    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    labels_dir = Path(args.labels_dir).resolve() if args.labels_dir else (dataset_dir / "labels")
    out_root = Path(args.out_dir).resolve()
    methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    if args.splits:
        splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    else:
        splits = _load_manifest_splits(dataset_dir)

    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "dataset_dir": str(dataset_dir).replace("\\", "/"),
                "labels_dir": str(labels_dir).replace("\\", "/"),
                "methods": methods,
                "track": str(args.track).lower(),
                "splits": splits,
                "max_items": int(args.max_items),
                "protocol": args.protocol,
                "train_track": args.train_track,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    for m in methods:
        method = _get_method(m, args)
        method_dir = run_dir / "preds" / method.name
        for sp in splits:
            preds = run_method_on_split(
                method,
                dataset_dir=dataset_dir,
                labels_dir=labels_dir,
                split=sp,
                track=str(args.track),
                max_items=int(args.max_items),
            )
            if not preds:
                continue
            out_path = method_dir / f"pred_{sp}.jsonl"
            _write_pred_jsonl(
                out_path,
                preds,
                split=sp,
                input_track=str(args.track),
                protocol=args.protocol,
                train_track=args.train_track,
                method_name=method.name,
            )

    print(f"[OK] Probes finished. Outputs at: {str(run_dir).replace('\\', '/')}")


if __name__ == "__main__":
    main()


