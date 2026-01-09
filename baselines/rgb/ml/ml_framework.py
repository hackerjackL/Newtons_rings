
import sys
import os
import numpy as np
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from baselines.common.dataset_utils import NewtonRingsDataset
from baselines.common.metrics import calculate_metrics, print_metrics
from baselines.common.ml_utils import preprocess_gray, feat_hog, feat_lbp, feat_glcm, feat_gabor, feat_sobel_stats, feat_fft_stats
from benchmark.plotting import plot_scatter, plot_residuals, plot_domain_comparison

def run_ml_baseline(dataset_root, feature_type="hog", model_type="rf", use_physics=True, save_dir="runs/ml", mode="rgb"):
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
        "combo": lambda g: np.hstack([feat_hog(g), feat_lbp(g)]) # Example combo
    }
    if feature_type not in extractors:
        raise ValueError(f"Unknown feature type: {feature_type}")
    extractor = extractors[feature_type]
    
    # 2. Select Model
    if model_type == "rf":
        model = RandomForestRegressor(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42)
    elif model_type == "svr":
        model = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=.1)
    elif model_type == "xgb": # Actually GradientBoosting from sklearn for minimal deps
        model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    elif model_type == "ridge":
        model = Ridge(alpha=1.0)
    elif model_type == "knn":
        model = KNeighborsRegressor(n_neighbors=5)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # 3. Load Data & Extract Features
    def load_and_extract(split):
        ds = NewtonRingsDataset(dataset_root, split=split, mode=mode)
        if len(ds) == 0: return None, None, None
        
        X, y, domains = [], [], []
        for i in tqdm(range(len(ds)), desc=f"Extracting {split} ({feature_type})"):
            img, target, meta = ds[i]
            gray = preprocess_gray(img)
            feat = extractor(gray)
            
            if use_physics:
                # Normalize wavelength (approx 400nm to 700nm)
                w_norm = (meta['wavelength'] - 400e-9) / (300e-9)
                # n_index is usually 1.0 to 1.5
                n_norm = (meta['n_index'] - 1.0) / 0.5
                feat = np.append(feat, [w_norm, n_norm])
                
            X.append(feat)
            y.append(target.item())
            domains.append(meta['domain'])
        return np.array(X), np.array(y), np.array(domains)

    X_train, y_train, _ = load_and_extract("train")
    if X_train is None:
        print("No training data.")
        return

    print(f"Training {model_type.upper()} on {len(X_train)} samples with {X_train.shape[1]} features...")
    model.fit(X_train, y_train)
    
    X_test, y_test, domains = load_and_extract("test")
    if X_test is None:
        print("No test data.")
        return
        
    y_pred = model.predict(X_test)
    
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
    
    # Plotting
    plot_scatter(y_test, y_pred, domains, str(save_dir), f"{feature_type.upper()} + {model_type.upper()} ({mode})")
    
    print(f"Done. Results saved to {save_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Newton's Rings ML Baseline Framework")
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument("--feature", default="hog", choices=["hog", "lbp", "glcm", "gabor", "sobel", "fft", "combo"], help="Feature type")
    parser.add_argument("--model", default="rf", choices=["rf", "svr", "xgb", "ridge", "knn"], help="Model type")
    parser.add_argument("--mode", default="rgb", choices=["rgb", "raw"], help="Data mode")
    parser.add_argument("--save_dir", default="runs/ml_default", help="Directory to save results")
    parser.add_argument("--no_physics", action="store_false", dest="use_physics", help="Disable physics features")
    parser.set_defaults(use_physics=True)
    
    args = parser.parse_args()
    run_ml_baseline(args.root, args.feature, args.model, args.use_physics, args.save_dir, args.mode)
