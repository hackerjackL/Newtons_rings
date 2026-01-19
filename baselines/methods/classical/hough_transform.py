
import os
import sys
import cv2
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from sklearn.linear_model import HuberRegressor, RANSACRegressor
from concurrent.futures import ProcessPoolExecutor

# Add project root to path to import common modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset import NewtonRingsDataset
from benchmark.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter, plot_residuals, plot_domain_comparison

def process_single_image(args):
    """
    Worker function for Hough Transform.
    """
    img, wavelength, n_index, pixel_size, center_x, center_y = args
    
    if not isinstance(img, np.ndarray):
        img = np.array(img)
        
    h, w = img.shape[:2]
    
    # Dynamic center detection if not provided (or default 256.0 is suspect)
    # We trust the passed center_x/y if it's reasonable, but if it's exactly 256.0 and image is not 512x512, we adjust.
    if center_x == 256.0 and w != 512:
        center_x = w / 2.0
    if center_y == 256.0 and h != 512:
        center_y = h / 2.0
        
    # Dynamic Hough Parameters based on image size
    # Base scale relative to 512px
    scale = min(h, w) / 512.0
    dp = 1.2
    min_dist = int(30 * scale)
    param1 = 50
    param2 = 30
    min_radius = int(20 * scale)
    max_radius = int(min(h, w) / 2 * 0.95) # Max radius slightly less than half image size

    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
        
    # Handle 16-bit Raw / Float
    # Robust Min-Max normalization to handle low-light/low-bit-usage Raw data
    if gray.dtype == np.uint16 or gray.dtype == np.float32 or gray.dtype == np.float64:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Ensure uint8 (for 8-bit inputs)
    if gray.dtype != np.uint8:
        gray = gray.astype(np.uint8)
        
    # Enhance contrast
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        # Blur to reduce noise
        # Kernel size must be odd
        k_size = int(7 * scale)
        if k_size % 2 == 0: k_size += 1
        gray_blur = cv2.GaussianBlur(gray, (k_size, k_size), 1.5)
        
        # Detect circles
        circles = cv2.HoughCircles(
            gray_blur, 
            cv2.HOUGH_GRADIENT, 
            dp=dp, 
            minDist=min_dist,
            param1=param1,
            param2=param2,
            minRadius=min_radius,
            maxRadius=max_radius
        )
        
        if circles is not None:
            circles = circles[0, :]
            # Filter circles that are close to the expected center
            # Tolerance scaled by image size
            tol = 50 * scale
            dist_to_center = np.sqrt((circles[:, 0] - center_x)**2 + (circles[:, 1] - center_y)**2)
            valid_mask = dist_to_center < tol 
            
            if np.any(valid_mask):
                valid_circles = circles[valid_mask]
                # Newton's rings: r_m^2 = m * lambda * R / n
                radii = np.sort(valid_circles[:, 2]) * pixel_size
                r2 = radii**2
                
                # Use RANSAC to fit r^2 = m * slope
                # We try different starting m values (m=1, 2, 3...) to find the best fit
                best_r2_score = -float('inf')
                best_R = np.nan
                
                if len(r2) >= 3:
                    for start_m in [1, 2, 3, 4, 5]:
                        m_indices = np.arange(start_m, start_m + len(r2)).reshape(-1, 1)
                        try:
                            ransac = RANSACRegressor(residual_threshold=(20*pixel_size*scale)**2)
                            ransac.fit(m_indices, r2)
                            score = ransac.score(m_indices, r2)
                            if score > best_r2_score:
                                best_r2_score = score
                                slope = ransac.estimator_.coef_[0]
                                best_R = (slope * n_index) / wavelength
                        except Exception:
                            continue
                    
                    if not np.isnan(best_R):
                        return float(best_R)
                
                # Fallback to diff method if RANSAC fails
                if len(r2) >= 2:
                    dr2 = np.diff(r2)
                    valid_dr2 = dr2[dr2 > (10 * pixel_size * scale)**2] 
                    if len(valid_dr2) > 0:
                        slope = np.median(valid_dr2)
                        return float((slope * n_index) / wavelength)
                
                return np.nan
            
    except cv2.error as e:
        print(f"[Error] OpenCV error in Hough: {e}")
    except Exception as e:
        print(f"[Error] Unexpected error in process_single_image: {e}")
        
    return np.nan

def run_baseline(dataset_root, split="test", save_dir="runs/classical_hough"):
    print(f"Running Hough Transform Analysis on {split} set (Multiprocessing)...")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Calibration (Disabled for pure physical evaluation)
    print("Calibration disabled for pure physical model verification.")
    calibrator = None

    # 2. Evaluation
    dataset = NewtonRingsDataset(dataset_root, split=split, mode="rgb")
    
    tasks = []
    y_true = []
    domains = []
    
    for i in range(len(dataset)):
        img, target, meta = dataset[i]
        tasks.append((
            np.array(img),
            meta['wavelength'],
            meta['n_index'],
            meta['pixel_size'],
            meta.get('center_x', 256.0),
            meta.get('center_y', 256.0)
        ))
        y_true.append(meta['target_m'])
        domains.append(meta.get("domain", "unknown"))
        
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        R_raw_list = list(tqdm(executor.map(process_single_image, tasks), total=len(tasks), desc="Evaluating"))
        
    y_pred = []
    final_y_true = []
    final_domains = []
    
    for r, t, d in zip(R_raw_list, y_true, domains):
        if np.isfinite(r):
            if calibrator:
                val = calibrator.predict([[r]])[0]
            else:
                val = r
            y_pred.append(val)
            final_y_true.append(t)
            final_domains.append(d)
            
    y_true = np.array(final_y_true)
    y_pred = np.array(y_pred)
    domains = np.array(final_domains)

    # Metrics
    m_total = calculate_metrics(y_true, y_pred)
    unique_domains = np.unique(domains)
    per_domain_metrics = {}
    for d in unique_domains:
        mask = (domains == d)
        per_domain_metrics[d] = calculate_metrics(y_true[mask], y_pred[mask])
            
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "Hough Transform",
        "split": split,
        "overall": m_total,
        "per_domain": per_domain_metrics
    }
    
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    df_results = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred, 'domain': domains})
    df_results.to_csv(save_dir / "results.csv", index=False)
    
    plot_scatter(y_true, y_pred, domains, str(save_dir), "Hough Transform: True vs Predicted")
    plot_residuals(y_true, y_pred, domains, str(save_dir))
    plot_domain_comparison(per_domain_metrics, str(save_dir))
    
    print("\n--- Hough Transform Analysis Results ---")
    print_metrics(m_total)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--save_dir", type=str, default="runs/classical_hough")
    args = parser.parse_args()
    run_baseline(args.root, args.split, args.save_dir)
