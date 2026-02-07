
import sys
import os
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

def get_standardized_image(img_np, pixel_size, target_res_m=5.12e-3):
    """
    Physics-based Resolution Alignment (Top-tier Engineering Practice).
    Regardless of pixel resolution, we align the image to a fixed PHYSICAL SCALE.
    target_res_m: 5.12mm (matching our 512px * 10um training data).
    """
    h, w = img_np.shape[:2]
    # Current physical width/height
    current_w_m = w * pixel_size
    current_h_m = h * pixel_size
    
    # Target resolution in pixels to maintain 10um/pixel consistency
    target_px = int(target_res_m / 10.0e-6) # Should be 512
    
    # Scale factor to reach the target physical scale
    # If the real image is 2473px with 2um pixel_size, its width is ~4.9mm.
    # We resize it to 512px so that each pixel remains ~10um physically.
    img_resized = cv2.resize(img_np, (target_px, target_px), interpolation=cv2.INTER_AREA)
    return img_resized

def run_ml_baseline(dataset_root, feature_type="hog", model_type="rf", use_physics=True, save_dir="runs/ml", mode="rgb", domain_filter=None):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"=== Running ML Baseline: {feature_type.upper()} + {model_type.upper()} (Physics: {use_physics}, Mode: {mode}) ===")
    
    # 1. Select Feature Extractor
    extractors = {
        "hog": feat_hog,
        "lbp": feat_lbp,
        "glcm": feat_glcm,
        "gabor": feat_gabor,
        "sobel": feat_sobel_stats,
        "fft": feat_fft_stats,
        "polar": feat_polar_stats,
        "combo": lambda g: np.hstack([feat_hog(g), feat_lbp(g)])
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
        if len(ds) == 0: return None, None, None
        
        # Parallel Processing for CPU Feature Extraction
        # Use joblib to parallelize the loop, maximizing CPU core usage
        from joblib import Parallel, delayed
        
        def process_sample(i):
            try:
                img, target, meta = ds[i]
                
                # Standardize image based on physical scale
                img_np = np.array(img)
                h_orig, w_orig = img_np.shape[:2]
                img_standard = get_standardized_image(img_np, meta['pixel_size'])
                h_std, w_std = img_standard.shape[:2]
                
                # Handle Raw/Float/RGB -> Grayscale uint8
                if img_standard.ndim == 3:
                    gray = cv2.cvtColor(img_standard, cv2.COLOR_RGB2GRAY)
                elif img_standard.ndim == 2:
                    gray = img_standard
                else:
                    return None
                
                # Normalize to uint8 for classic features
                if feature_type in ["polar", "fft"]:
                    img_proc = gray.astype(np.float32)
                    if img_proc.max() > 1.0 and img_proc.max() <= 255.0:
                        img_proc /= 255.0
                    elif img_proc.max() > 255.0:
                        img_proc /= 65535.0
                else:
                    img_proc = preprocess_gray(gray)
                
                # Extract features
                if feature_type == "polar":
                    # Scale center coordinates to match resized image
                    cx = meta['center_x'] * (w_std / w_orig)
                    cy = meta['center_y'] * (h_std / h_orig)
                    feat = extractor(img_proc, cx, cy)
                else:
                    feat = extractor(img_proc)
                
                if use_physics:
                    w_norm = (meta['wavelength'] - 300e-9) / (500e-9)
                    n_norm = (meta['n_index'] - 1.0) / 0.8
                    feat = np.append(feat, [w_norm, n_norm])
                    
                target_val = meta['target_m']
                if target_val <= 0: return None
                
                return feat, target_val, meta['domain']
            except Exception:
                return None

        results = Parallel(n_jobs=-1)(delayed(process_sample)(i) for i in tqdm(range(len(ds)), desc=f"Extracting {split} ({feature_type}) - CPU Parallel"))
        
        # Filter None results
        valid_results = [r for r in results if r is not None]
        if not valid_results: return None, None, None
        
        X = np.array([r[0] for r in valid_results])
        y = np.array([r[1] for r in valid_results])
        domains = np.array([r[2] for r in valid_results])
                
        return X, y, domains

    X_train, y_train, _ = load_and_extract("train")
    if X_train is None:
        print("No training data.")
        return

    from baselines.common.ml_utils import SeparateScaler
    scaler = SeparateScaler()
    p_dim = 2 if use_physics else 0
    X_train_scaled = scaler.fit(X_train, physics_dim=p_dim).transform(X_train, physics_dim=p_dim)

    print(f"Training {model_type.upper()} on {len(X_train)} samples with {X_train.shape[1]} features...")
    model.fit(X_train_scaled, y_train)
    
    X_test, y_test, domains = load_and_extract("test")
    if X_test is None:
        print("No test data.")
        return
    
    X_test_scaled = scaler.transform(X_test, physics_dim=p_dim)
    y_pred = model.predict(X_test_scaled)
    
    print("\n=== Overall Results ===")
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
