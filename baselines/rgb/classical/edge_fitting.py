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
from sklearn.linear_model import HuberRegressor
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LinearRegression

# Add project root to path to import common modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset_utils import NewtonRingsDataset
from baselines.common.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter, plot_residuals, plot_domain_comparison

def _to_gray01(img_uint: np.ndarray) -> np.ndarray:
    if img_uint.ndim == 3:
        if img_uint.shape[2] == 3:
            # Normal RGB
            if img_uint.dtype == np.uint16:
                rgb01 = img_uint.astype(np.float64) / 65535.0
            else:
                rgb01 = img_uint.astype(np.float64) / 255.0
            return 0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]
        else:
            # Bayer packed in 3 channels or other format
            img_8 = (img_uint >> 8).astype(np.uint8) if img_uint.dtype == np.uint16 else img_uint.astype(np.uint8)
            gray = img_8.mean(axis=2).astype(np.uint8)
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
            return gray.astype(np.float64) / 255.0
            
    if img_uint.ndim == 2:
        # Single channel (Bayer)
        # Apply 2x2 mean pooling to remove Bayer mosaic
        if img_uint.dtype == np.uint16:
            img_8 = (img_uint >> 8).astype(np.uint8)
        else:
            img_8 = img_uint
            
        h, w = img_8.shape
        img_8_reshaped = img_8[:h-h%2, :w-w%2].reshape(h//2, 2, w//2, 2)
        gray_small = img_8_reshaped.mean(axis=(1, 3)).astype(np.uint8)
        gray = cv2.resize(gray_small, (w, h), interpolation=cv2.INTER_LINEAR)
        # Add normalization for robust edge detection on RAW
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        return gray.astype(np.float64) / 255.0
        
    return img_uint.astype(np.float64) / 255.0

def process_single_image(args):
    """
    Worker function for Edge Fitting.
    """
    img, wavelength, n_index, pixel_size, visibility, read_noise, blur_sigma, cx, cy = args
    
    if not isinstance(img, np.ndarray):
        img = np.array(img)
        
    gray01 = _to_gray01(img)
    gray = (gray01 * 255.0).astype(np.uint8)
    
    ksize = int(max(5, min(9, 2 * int(round(blur_sigma)) + 1)))
    gray = cv2.GaussianBlur(gray, (ksize, ksize), 0)
    
    lo = 20
    hi = 60
    edges = cv2.Canny(gray, lo, hi)
    
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_radii = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0: continue
        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        
        if circularity > 0.5 and area > 100:
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            if abs(x - cx) < 20 and abs(y - cy) < 20:
                valid_radii.append(radius * pixel_size)
            
    if len(valid_radii) < 2:
        return np.nan
        
    valid_radii = sorted(list(set(valid_radii)))
    
    # Fit R to radii: r^2 = m * lambda * R / n
    # y = r^2, x = m (index)
    y = np.array(valid_radii)**2
    x = np.arange(1, len(y) + 1).reshape(-1, 1)
    
    model = LinearRegression(fit_intercept=False)
    model.fit(x, y)
    
    slope = model.coef_[0]
    R = (slope * n_index) / wavelength
    return float(R)

def run_baseline(dataset_root, split="test", save_dir="runs/classical_edge_fitting"):
    print(f"Running Edge Fitting Analysis on {split} set (Multiprocessing)...")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Calibration
    print("Calibrating Edge Fitting...")
    train_dataset = NewtonRingsDataset(dataset_root, split="train", mode="raw")
    calibrator = None
    
    if len(train_dataset) > 0:
        cal_indices = np.random.choice(len(train_dataset), min(200, len(train_dataset)), replace=False)
        
        tasks = []
        targets = []
        for idx in cal_indices:
            img, target, meta = train_dataset[idx]
            
            # Determine center
            if hasattr(img, 'shape'):
                h, w = img.shape[:2]
            else:
                w, h = img.size
            cx, cy = meta.get("center_x", w/2), meta.get("center_y", h/2)
            
            tasks.append((
                np.array(img),
                meta['wavelength'],
                meta['n_index'],
                meta['pixel_size'],
                meta.get("visibility", 0.5),
                meta.get("read_noise_e", 5.0),
                meta.get("blur_sigma_px", 1.0),
                cx, cy
            ))
            targets.append(meta['target_m'])
            
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
            results = list(tqdm(executor.map(process_single_image, tasks), total=len(tasks), desc="Calibrating"))
            
        y_raw_cal = []
        y_true_cal = []
        for r, t in zip(results, targets):
            if np.isfinite(r):
                y_raw_cal.append(r)
                y_true_cal.append(t)
                
        if len(y_raw_cal) > 10:
            calibrator = HuberRegressor()
            calibrator.fit(np.array(y_raw_cal).reshape(-1, 1), np.array(y_true_cal))
        else:
            print("Warning: Not enough valid samples for calibration.")

    # 2. Evaluation
    dataset = NewtonRingsDataset(dataset_root, split=split, mode="raw")
    
    tasks = []
    y_true = []
    domains = []
    
    for i in range(len(dataset)):
        img, target, meta = dataset[i]
        
        # Determine center
        if hasattr(img, 'shape'):
            h, w = img.shape[:2]
        else:
            w, h = img.size
        cx, cy = meta.get("center_x", w/2), meta.get("center_y", h/2)
        
        tasks.append((
            np.array(img),
            meta['wavelength'],
            meta['n_index'],
            meta['pixel_size'],
            meta.get("visibility", 0.5),
            meta.get("read_noise_e", 5.0),
            meta.get("blur_sigma_px", 1.0),
            cx, cy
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

    if len(y_true) == 0:
        print("Error: No valid predictions were made.")
        return

    # Metrics
    m_total = calculate_metrics(y_true, y_pred)
    unique_domains = np.unique(domains)
    per_domain_metrics = {}
    for d in unique_domains:
        mask = (domains == d)
        per_domain_metrics[d] = calculate_metrics(y_true[mask], y_pred[mask])
            
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "Edge Fitting",
        "split": split,
        "overall": m_total,
        "per_domain": per_domain_metrics
    }
    
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    df_results = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred, 'domain': domains})
    df_results.to_csv(save_dir / "results.csv", index=False)
    
    plot_scatter(y_true, y_pred, domains, str(save_dir), "Edge Fitting: True vs Predicted")
    plot_residuals(y_true, y_pred, domains, str(save_dir))
    plot_domain_comparison(per_domain_metrics, str(save_dir))
    
    print("\n=== Edge Fitting Results ===")
    print_metrics(m_total)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--save_dir", type=str, default="runs/classical_edge_fitting")
    args = parser.parse_args()
    run_baseline(args.root, args.split, args.save_dir)
