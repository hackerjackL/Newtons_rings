"""
Training script for Machine Learning baselines.

Extracts features from training data and trains ML models.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.ml_baseline import MLBaseline
from baselines.ml_features import extract_image_features
from baselines.radial_fit import _to_gray01

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def load_training_data(
    labels_path: Path,
    dataset_dir: Path,
    track: str = "srgb",
    max_samples: int | None = None,
) -> tuple[List[Dict], List[float], List[float], List[float]]:
    """Load training data and extract features."""
    samples = []
    gt_R_list = []
    gt_cx_list = []
    gt_cy_list = []
    
    with labels_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    
    print(f"Loading {len(samples)} samples...")
    
    features_list = []
    
    for sample in tqdm(samples, desc="Extracting features"):
        sp = sample["sim_params"]
        
        # Load image
        images = sample.get("images", {})
        img_rel = images.get(track) or sample.get("image", "")
        img_path = dataset_dir / img_rel
        
        if not img_path.exists():
            continue
        
        if HAS_PIL:
            img = np.array(Image.open(img_path).convert("RGB"))
        else:
            import cv2
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get ground truth
        gt_R_m = float(sp["curvature_radius_m"])
        w = float(sp["image_width"])
        h = float(sp["image_height"])
        dx = float(sp.get("center_dx_px", 0.0))
        dy = float(sp.get("center_dy_px", 0.0))
        gt_cx = (w - 1) / 2.0 + dx
        gt_cy = (h - 1) / 2.0 + dy
        
        # Public constants
        pixel_size_m = float(sp.get("pixel_size_m", 1e-5))
        wavelength_m = float(sp.get("wavelength_m", 5.5e-7))
        refractive_index = float(sp.get("refractive_index", 1.0))
        
        # Extract features (using ground truth center for training)
        features = extract_image_features(
            img,
            gt_cx,
            gt_cy,
            pixel_size_m,
            wavelength_m,
            refractive_index,
        )
        
        features_list.append(features)
        gt_R_list.append(gt_R_m)
        gt_cx_list.append(gt_cx)
        gt_cy_list.append(gt_cy)
    
    return features_list, gt_R_list, gt_cx_list, gt_cy_list


def train_ml_baseline(
    model_type: str,
    train_labels_path: Path,
    val_labels_path: Path,
    dataset_dir: Path,
    track: str = "srgb",
    save_dir: Path = Path("runs/ml_models"),
    **kwargs,
) -> Path:
    """Train ML baseline model."""
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading training data...")
    train_features, train_R, train_cx, train_cy = load_training_data(
        train_labels_path, dataset_dir, track
    )
    
    print("Loading validation data...")
    val_features, val_R, val_cx, val_cy = load_training_data(
        val_labels_path, dataset_dir, track
    )
    
    if len(train_features) == 0:
        raise ValueError("No training samples found")
    
    # Convert to numpy
    X_train = np.array(train_features)
    y_train_R = np.array(train_R)
    y_train_cx = np.array(train_cx)
    y_train_cy = np.array(train_cy)
    
    X_val = np.array(val_features)
    y_val_R = np.array(val_R)
    y_val_cx = np.array(val_cx)
    y_val_cy = np.array(val_cy)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Feature dimension: {X_train.shape[1]}")
    
    # Create and train models
    baseline = MLBaseline(model_type=model_type, **kwargs)
    
    print(f"\nTraining {model_type} model for R...")
    baseline.model_R.fit(X_train, y_train_R)
    train_R_pred = baseline.model_R.predict(X_train)
    val_R_pred = baseline.model_R.predict(X_val)
    train_R_mae = np.mean(np.abs(train_R_pred - y_train_R))
    val_R_mae = np.mean(np.abs(val_R_pred - y_val_R))
    print(f"Train R MAE: {train_R_mae:.6f}, Val R MAE: {val_R_mae:.6f}")
    
    print(f"\nTraining {model_type} model for center x...")
    baseline.model_cx.fit(X_train, y_train_cx)
    train_cx_pred = baseline.model_cx.predict(X_train)
    val_cx_pred = baseline.model_cx.predict(X_val)
    train_cx_mae = np.mean(np.abs(train_cx_pred - y_train_cx))
    val_cx_mae = np.mean(np.abs(val_cx_pred - y_val_cx))
    print(f"Train cx MAE: {train_cx_mae:.4f}, Val cx MAE: {val_cx_mae:.4f}")
    
    print(f"\nTraining {model_type} model for center y...")
    baseline.model_cy.fit(X_train, y_train_cy)
    train_cy_pred = baseline.model_cy.predict(X_train)
    val_cy_pred = baseline.model_cy.predict(X_val)
    train_cy_mae = np.mean(np.abs(train_cy_pred - y_train_cy))
    val_cy_mae = np.mean(np.abs(val_cy_pred - y_val_cy))
    print(f"Train cy MAE: {train_cy_mae:.4f}, Val cy MAE: {val_cy_mae:.4f}")
    
    # Save models
    model_path = save_dir / f"{model_type}_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "R": baseline.model_R,
            "cx": baseline.model_cx,
            "cy": baseline.model_cy,
        }, f)
    
    print(f"\nModel saved to: {model_path}")
    return model_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, required=True,
                        choices=["random_forest", "svr", "xgboost", "gradient_boosting", "ridge"])
    parser.add_argument("--train_labels", type=Path, required=True)
    parser.add_argument("--val_labels", type=Path, required=True)
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--track", type=str, default="srgb")
    parser.add_argument("--save_dir", type=Path, default=Path("runs/ml_models"))
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    
    args = parser.parse_args()
    
    kwargs = {}
    if args.n_estimators:
        kwargs["n_estimators"] = args.n_estimators
    if args.max_depth:
        kwargs["max_depth"] = args.max_depth
    if args.learning_rate:
        kwargs["learning_rate"] = args.learning_rate
    if args.C:
        kwargs["C"] = args.C
    if args.alpha:
        kwargs["alpha"] = args.alpha
    
    train_ml_baseline(
        model_type=args.model_type,
        train_labels_path=args.train_labels,
        val_labels_path=args.val_labels,
        dataset_dir=args.dataset_dir,
        track=args.track,
        save_dir=args.save_dir,
        **kwargs,
    )

