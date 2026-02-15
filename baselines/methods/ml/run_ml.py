
import sys
import os
import torch
import numpy as np
import json
import pandas as pd
import cv2
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import xgboost as xgb

sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from baselines.common.dataset import NewtonRingsDataset
import joblib
from benchmark.metrics import calculate_metrics, print_metrics
from baselines.common.ml_utils import preprocess_gray, feat_hog, feat_lbp, feat_glcm, feat_gabor, feat_sobel_stats, feat_fft_stats, feat_polar_stats
from benchmark.plotting import plot_scatter, plot_residuals, plot_domain_comparison

def run_ml_baseline(dataset_root, feature_type="hog", model_type="rf", use_physics=True, save_dir="runs/ml", mode="rgb", domain_filter=None):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"=== Running ML Baseline: {feature_type.upper()} + {model_type.upper()} (Physics: {use_physics}, Mode: {mode}) ===")
    
    # 1. Select Feature Extractor
    # Note: 'polar' and 'combo' require center coordinates
    extractors = {
        "hog": lambda g, cx, cy: feat_hog(g),
        "lbp": lambda g, cx, cy: feat_lbp(g),
        "glcm": lambda g, cx, cy: feat_glcm(g),
        "gabor": lambda g, cx, cy: feat_gabor(g),
        "sobel": lambda g, cx, cy: feat_sobel_stats(g),
        "fft": lambda g, cx, cy: feat_fft_stats(g),
        "polar": feat_polar_stats,
        "combo": lambda g, cx, cy: np.hstack([
            feat_polar_stats(g, cx, cy),
            feat_fft_stats(g),
            feat_sobel_stats(g)
        ])
    }
    if feature_type not in extractors:
        raise ValueError(f"Unknown feature type: {feature_type}")
    extractor = extractors[feature_type]
    
    # 2. Select Model
    # Use make_pipeline with StandardScaler for all models.
    # This is crucial for distance-based models (SVR, KNN, Ridge) 
    # and doesn't hurt tree-based models (RF, XGB).
    
    if model_type == "rf":
        base_model = RandomForestRegressor(n_estimators=200, max_depth=25, n_jobs=-1, random_state=42)
    elif model_type == "svr":
        base_model = SVR(kernel='rbf', C=1000, gamma='scale', epsilon=.01)
    elif model_type == "xgb":
        base_model = xgb.XGBRegressor(
            n_estimators=200, 
            learning_rate=0.05, 
            max_depth=6, 
            n_jobs=-1,
            random_state=42
        )
    elif model_type == "ridge":
        base_model = Ridge(alpha=1.0)
    elif model_type == "knn":
        base_model = KNeighborsRegressor(n_neighbors=5, n_jobs=-1)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model = base_model

    # 3. Load Data & Extract Features
    def load_and_extract(split):
        ds = NewtonRingsDataset(dataset_root, split=split, mode=mode, target_range=None)
        if len(ds) == 0: return None, None, None, None
        
        # Parallel Processing for CPU Feature Extraction
        from joblib import Parallel, delayed
        
        def process_sample(i):
            try:
                img, target, meta = ds[i]
                
                # img is already standardized by NewtonRingsDataset to image_size (default 448)
                if torch.is_tensor(img):
                    img_np = img.detach().cpu().numpy()
                    if img_np.ndim == 3:
                        img_np = np.transpose(img_np, (1, 2, 0))
                else:
                    img_np = np.asarray(img)
                
                # Ensure it's in uint8 range [0, 255] for OpenCV features
                if img_np.dtype != np.uint8:
                    img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
                
                if img_np.ndim == 3:
                    if img_np.shape[2] == 3:
                        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
                    else:
                        gray = img_np[:, :, 0]
                else:
                    gray = img_np
                
                # Extract features using center from meta (scaled by NewtonRingsDataset)
                # Note: NewtonRingsDataset resizes to 448 by default. 
                # The centers in meta are also scaled accordingly.
                cx, cy = meta['center_x'], meta['center_y']
                feat = extractor(gray, cx, cy)
                
                if use_physics:
                    # Append physics features (already normalized in meta or can be done here)
                    w_norm = (meta['wavelength'] - 300e-9) / (500e-9)
                    n_norm = (meta['n_index'] - 1.0) / 0.8
                    feat = np.append(feat, [w_norm, n_norm])
                
                return feat, target, meta['domain'], meta
            except Exception:
                return None

        # Use a safe number of workers to avoid memory/deadlock issues
        num_cpus = os.cpu_count()
        n_workers = max(1, num_cpus // 2)
        print(f"Using {n_workers} workers for feature extraction...")
        
        results = Parallel(n_jobs=n_workers, backend="loky")(
            delayed(process_sample)(i) for i in tqdm(range(len(ds)), desc=f"Extracting {split} ({feature_type})")
        )
        
        # Filter None results
        valid_results = [r for r in results if r is not None]
        if not valid_results: return None, None, None, None
        
        X = np.array([r[0] for r in valid_results])
        y = np.array([r[1] for r in valid_results])
        domains = np.array([r[2] for r in valid_results])
        metas = [r[3] for r in valid_results]
                
        return X, y, domains, metas

    X_train, y_train, _, _ = load_and_extract("train")
    if X_train is None:
        print("No training data.")
        return

    from baselines.common.ml_utils import SeparateScaler
    scaler = SeparateScaler()
    p_dim = 2 if use_physics else 0
    X_train_scaled = scaler.fit(X_train, physics_dim=p_dim).transform(X_train, physics_dim=p_dim)

    print(f"Training {model_type.upper()} on {len(X_train)} samples with {X_train.shape[1]} features...")
    model.fit(X_train_scaled, y_train)
    
    def denormalize(x):
        log_xi = x * (6.0 - 2.0) + 2.0
        return 10**log_xi

    X_test, y_test_xi_norm, domains, metas_test = load_and_extract("test")
    if X_test is None:
        print("No test data.")
        return
    
    X_test_scaled = scaler.transform(X_test, physics_dim=p_dim)
    y_pred_xi_norm = model.predict(X_test_scaled)
    
    # Settlement: Convert xi back to R
    preds_r, gts_r = [], []
    for i in range(len(y_pred_xi_norm)):
        meta = metas_test[i]
        
        # Predicted R
        xi_pred = denormalize(y_pred_xi_norm[i])
        # R = xi * n * d_eff^2 / lambda
        # d_eff is the effective pixel size after resizing/cropping
        d_eff = meta['pixel_size'] / meta['effective_scale']
        r_pred = xi_pred * meta['n_index'] * (d_eff**2) / meta['wavelength']
        
        # Ground Truth R
        r_gt = meta['target_m']
        
        preds_r.append(r_pred)
        gts_r.append(r_gt)

    y_test = np.array(gts_r)
    y_pred = np.array(preds_r)

    print("\n=== Overall Results (Radius R) ===")
    metrics_total = calculate_metrics(y_test, y_pred)
    print_metrics(metrics_total)
    
    unique_domains = np.unique(domains)
    per_domain_metrics = {}
    print("\n=== Per-Domain Results ===")
    for d in unique_domains:
        mask = (domains == d)
        per_domain_metrics[str(d)] = calculate_metrics(y_test[mask], y_pred[mask])
        print(f"Domain: {d}")
        print_metrics(per_domain_metrics[str(d)])
        
    # Save Results
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feature": feature_type,
        "model": model_type,
        "use_physics": use_physics,
        "mode": mode,
        "metrics_total": metrics_total,
        "per_domain_metrics": per_domain_metrics
    }
    with open(save_dir / f"results_{feature_type}_{model_type}_{mode}.json", 'w') as f:
        json.dump(results, f, indent=4)
    
    # Model Persistence: Save the trained model and scaler for real-world inference
    model_path = save_dir / f"model_{feature_type}_{model_type}_{mode}.joblib"
    joblib.dump({"model": model, "scaler": scaler}, model_path)
    print(f"Model and scaler persisted to {model_path}")
    
    # Plotting
    try:
        # Clip extreme values for plotting to prevent seaborn/matplotlib crashes
        y_pred_plot = np.clip(y_pred, 0, 10) # Radius is usually < 1.0m
        plot_scatter(y_test, y_pred_plot, domains, str(save_dir), f"{feature_type.upper()} + {model_type.upper()} ({mode})")
    except Exception as e:
        print(f"Warning: Plotting failed: {e}")
    
    print(f"Done. Results saved to {save_dir}")

def predict_real_image(model_path, image_path, feature_type, wavelength, n_index, pixel_size, center_x=None, center_y=None):
    """
    High-level Inference API for Real-world Images.
    Ensures physical alignment and consistent feature extraction.
    """
    # 1. Load model, scaler and image
    checkpoint = joblib.load(model_path)
    model = checkpoint["model"]
    scaler = checkpoint["scaler"]
    img = cv2.imread(image_path)
    if img is None: raise ValueError("Image not found")
    
    # 2. Physical Standardization
    # Resizes image so that each pixel corresponds to 10um, matching training data
    img_std = get_standardized_image(img, pixel_size)
    h_std, w_std = img_std.shape[:2]
    
    # Adjust center coordinates for resized image
    if center_x is None: center_x = w_std / 2.0
    if center_y is None: center_y = h_std / 2.0
    
    # 3. Preprocessing
    if img_std.ndim == 3:
        gray = cv2.cvtColor(img_std, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_std
    gray_uint8 = preprocess_gray(gray)
    
    # 4. Feature Extraction
    extractors = {
        "hog": feat_hog, "lbp": feat_lbp, "glcm": feat_glcm, 
        "gabor": feat_gabor, "sobel": feat_sobel_stats, 
        "fft": feat_fft_stats, "polar": feat_polar_stats
    }
    extractor = extractors[feature_type]
    
    if feature_type == "polar":
        feat = extractor(gray_uint8, center_x, center_y)
    else:
        feat = extractor(gray_uint8)
        
    # 5. Append Physics Features (Normalized)
    w_norm = (wavelength - 300e-9) / (500e-9)
    n_norm = (n_index - 1.0) / 0.8
    feat = np.append(feat, [w_norm, n_norm])
    
    # 6. Predict with scaling
    feat_scaled = scaler.transform(feat.reshape(1, -1), physics_dim=2)
    R_pred = model.predict(feat_scaled)[0]
    return R_pred

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Newton's Rings ML Baseline Framework")
    parser.add_argument("--dataset_root", required=True, help="Dataset root directory")
    parser.add_argument("--feature", default="hog", choices=["hog", "lbp", "glcm", "gabor", "sobel", "fft", "polar", "combo"], help="Feature type")
    parser.add_argument("--model", default="rf", choices=["rf", "svr", "xgb", "ridge", "knn"], help="Model type")
    parser.add_argument("--mode", default="rgb", choices=["rgb", "raw"], help="Data mode")
    parser.add_argument("--save_dir", default="runs/ml_default", help="Directory to save results")
    parser.add_argument("--domain", default=None, help="Filter by specific domain (e.g. precision_mono)")
    parser.add_argument("--no_physics", action="store_false", dest="use_physics", help="Disable physics features")
    parser.set_defaults(use_physics=True)
    
    args = parser.parse_args()
    run_ml_baseline(args.dataset_root, args.feature, args.model, args.use_physics, args.save_dir, args.mode, args.domain)
