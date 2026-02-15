
import os
import sys
import cv2
import json
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from sklearn.linear_model import HuberRegressor, RANSACRegressor
from joblib import Parallel, delayed

# Add project root to path to import common modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset import NewtonRingsDataset
from benchmark.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter, plot_residuals, plot_domain_comparison

def process_single_image(img_np, wavelength, n_index, pixel_size, center_x, center_y):
    """
    Worker function for Hough Transform using Polar Unwrapping (Classic Optical Method).
    """
    if img_np.ndim == 3 and img_np.shape[0] < 5:
        # CHW -> HWC
        img_np = img_np.transpose(1, 2, 0)
    
    if img_np.max() <= 1.01:
        img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
        
    h, w = img_np.shape[:2]
    
    if img_np.ndim == 3:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_np
        
    # 1. Normalize and Enhance
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
    # 2. Polar Transform (Classic method to turn concentric circles into lines)
    max_radius = min(h, w) // 2
    # Create polar image: rows=radius, cols=angle
    polar_img = cv2.warpPolar(gray, (max_radius, 720), (center_x, center_y), max_radius, cv2.WARP_POLAR_LINEAR)
    
    # 3. Radial Profile via Mean across angles
    # cv2.warpPolar output: (width, height) -> (radius, angle)
    # So we average across height (axis=0) to get profile along radius
    radial_profile = np.mean(polar_img, axis=0) # Shape: (max_radius,)
    
    # 4. Peak Detection
    from scipy.signal import find_peaks
    # Pre-smoothing
    radial_profile = cv2.GaussianBlur(radial_profile.reshape(1, -1), (1, 5), 0).flatten()
    
    # Find valleys (dark fringes)
    # Newton's rings: Dark fringes satisfy r^2 = m * R * lambda / n
    # We invert profile to find peaks at dark locations
    inv_profile = 255 - radial_profile
    peaks, _ = find_peaks(inv_profile, distance=max(5, len(radial_profile)//50), prominence=5)
    
    if len(peaks) < 2:
        return np.nan
        
    # 5. Physics Fitting (r^2 = m * slope)
    # Formula: r_m^2 = m * R * lambda / n
    # Slope = R * lambda / n
    # R = Slope * n / lambda
    
    radii = peaks * pixel_size
    r2 = radii**2
    
    best_r2_val = -np.inf
    best_R = np.nan
    
    # Robust fitting: try different starting orders 'm'
    # Because the first visible ring might not be m=1
    # Try m offset 1 to 5
    for offset in range(1, 6):
        m = np.arange(len(r2)) + offset
        
        # Fit linear model through origin (or near origin)
        # r^2 = slope * m + intercept (intercept should be small)
        if len(m) < 2: continue
        slope, intercept = np.polyfit(m, r2, 1)
        
        if slope <= 0: continue
        
        preds = slope * m + intercept
        
        # R^2 calculation
        ss_res = np.sum((r2 - preds)**2)
        ss_tot = np.sum((r2 - np.mean(r2))**2) + 1e-12
        r_squared = 1 - (ss_res / ss_tot)
        
        if r_squared > best_r2_val:
            best_r2_val = r_squared
            best_R = (slope * n_index) / wavelength
            
    return float(best_R)

def run_baseline(dataset_root, split="test", save_dir="runs/classical_hough", mode="rgb", use_physics=True):
    print(f"Running Hough Transform Baseline on {split} set (Mode: {mode}, Physics: {use_physics})...")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    dataset = NewtonRingsDataset(dataset_root, split=split, mode=mode)
    
    y_true, y_pred, domains = [], [], []
    
    tasks = []
    print(f"Loading and converting {len(dataset)} images to numpy...")
    for i in tqdm(range(len(dataset)), desc="Preparing Tasks"):
        img, target, meta = dataset[i]
        
        # Determine wavelength and n_index based on use_physics
        wavelength = meta['wavelength'] if use_physics else 550e-9
        n_index = meta['n_index'] if use_physics else 1.0
        
        # Convert to numpy in main process to avoid pickling tensors
        if torch.is_tensor(img):
            img_np = img.detach().cpu().numpy()
        else:
            img_np = np.asarray(img)
            
        tasks.append((
            img_np, 
            wavelength, 
            n_index, 
            meta['pixel_size'],
            meta.get('center_x', 256.0),
            meta.get('center_y', 256.0)
        ))
        y_true.append(meta['target_m'])
        domains.append(meta.get("domain", "unknown"))
        
    print(f"Processing {len(tasks)} images using joblib parallel...")
    num_workers = max(1, os.cpu_count() // 4) # Be more conservative
    
    y_pred = Parallel(n_jobs=num_workers, backend="loky")(
        delayed(process_single_image)(*task) for task in tqdm(tasks, desc="Hough Analysis")
    )
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    domains = np.array(domains)
    
    valid_mask = np.isfinite(y_pred) & (y_pred > 0)
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]
    domains = domains[valid_mask]
    
    if len(y_pred) == 0:
        print("No valid circles detected in any image.")
        return
        
    metrics_total = calculate_metrics(y_true, y_pred)
    
    # Per domain metrics
    unique_domains = np.unique(domains)
    per_domain_metrics = {}
    for d in unique_domains:
        mask = domains == d
        per_domain_metrics[d] = calculate_metrics(y_true[mask], y_pred[mask])
        
    results = {
        "method": "hough",
        "mode": mode,
        "use_physics": use_physics,
        "metrics_total": metrics_total,
        "per_domain_metrics": per_domain_metrics
    }
    
    with open(save_dir / f"metrics_{mode}.json", "w") as f:
        json.dump(results, f, indent=4)
    
    plot_scatter(y_true, y_pred, domains, str(save_dir), f"Hough ({mode}, Physics={use_physics})")
    print_metrics(metrics_total)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--mode", type=str, default="rgb", choices=["rgb", "raw"])
    parser.add_argument("--save_dir", type=str, default="runs/classical_hough")
    parser.add_argument("--use_physics", action="store_true", help="Use sample-specific wavelength and n_index")
    args = parser.parse_args()
    run_baseline(args.dataset_root, args.split, args.save_dir, args.mode, args.use_physics)
