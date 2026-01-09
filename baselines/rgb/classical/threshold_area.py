#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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
import functools

# Add project root to path to import common modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset_utils import NewtonRingsDataset
from baselines.common.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter, plot_residuals, plot_domain_comparison

def process_single_image(args):
    """
    Worker function for threshold area estimation.
    """
    img, wavelength, n_index, pixel_size, visibility, read_noise, blur_sigma, center_x, center_y = args
    
    if not isinstance(img, np.ndarray):
        img = np.array(img)
        
    if img.ndim == 3:
        # Handle Bayer RAW or normal RGB
        if img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            # Probably RAW with 1 channel but loaded as 3? 
            # Average channels to get a single grayscale
            gray = img.mean(axis=2).astype(np.uint8)
    elif img.ndim == 2:
        # Single channel (could be Bayer)
        # If it's 16-bit, scale to 8-bit
        if img.dtype == np.uint16:
            img_8 = (img >> 8).astype(np.uint8)
        else:
            img_8 = img
            
        # Robust Bayer pattern removal: 2x2 mean pooling
        # This is better than blur for classical methods on RAW
        h, w = img_8.shape
        img_8_reshaped = img_8[:h-h%2, :w-w%2].reshape(h//2, 2, w//2, 2)
        gray_small = img_8_reshaped.mean(axis=(1, 3)).astype(np.uint8)
        # Resize back to original size for consistent pixel_size handling
        gray = cv2.resize(gray_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        gray = img
        
    # Multi-stage thresholding to find rings more robustly
    best_R = np.nan
    best_r2_score = -float('inf')
    block = 31 if visibility >= 0.5 else 41
    
        # Try a few different threshold constants
    for c_val in [3, 5, 7, 9]:
        # For RAW images, adaptive thresholding might need different parameters
        # or the image might be very dark. Ensure we have enough contrast.
        gray_norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        thresh = cv2.adaptiveThreshold(gray_norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, block, c_val)
        
        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh)
        
        areas = []
        for i in range(1, num_labels):
            ccx, ccy = centroids[i]
            dist = np.sqrt((ccx - center_x)**2 + (ccy - center_y)**2)
            if dist > 250: continue
                
            area = stats[i, cv2.CC_STAT_AREA]
            if 100 < area < 150000:
                areas.append(area * (pixel_size**2))
        
        if len(areas) >= 3:
            areas = np.sort(np.unique(areas))
            # RANSAC fit: Area_m = m * (pi * lambda * R / n)
            for start_m in [1, 2]:
                m_indices = np.arange(start_m, start_m + len(areas)).reshape(-1, 1)
                try:
                    ransac = RANSACRegressor(min_samples=min(3, len(areas)))
                    ransac.fit(m_indices, areas)
                    score = ransac.score(m_indices, areas)
                    if score > best_r2_score:
                        best_r2_score = score
                        slope = ransac.estimator_.coef_[0]
                        best_R = (slope * n_index) / (np.pi * wavelength)
                except:
                    continue
                    
    return float(best_R) if not np.isnan(best_R) else np.nan

def run_baseline(dataset_root, split="test", save_dir="runs/classical_threshold_area"):
    print(f"Running Threshold Area Analysis on {split} set (Multiprocessing)...")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Calibration (Disabled for pure physical evaluation)
    print("Calibration disabled for pure physical model verification.")
    calibrator = None

    # 2. Evaluation
    dataset = NewtonRingsDataset(dataset_root, split=split, mode="raw")
    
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
            meta.get("visibility", 0.5),
            meta.get("read_noise_e", 5.0),
            meta.get("blur_sigma_px", 1.0),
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
        "method": "Threshold Area",
        "split": split,
        "overall": m_total,
        "per_domain": per_domain_metrics
    }
    
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    df_results = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred, 'domain': domains})
    df_results.to_csv(save_dir / "results.csv", index=False)
    
    plot_scatter(y_true, y_pred, domains, str(save_dir), "Threshold Area: True vs Predicted")
    plot_residuals(y_true, y_pred, domains, str(save_dir))
    plot_domain_comparison(per_domain_metrics, str(save_dir))
    
    print("\n=== Threshold Area Results ===")
    print_metrics(m_total)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--save_dir", type=str, default="runs/classical_threshold_area")
    args = parser.parse_args()
    run_baseline(args.root, args.split, args.save_dir)
