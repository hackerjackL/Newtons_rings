
import os
import sys
import numpy as np
import cv2
import json
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from datetime import datetime

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset import NewtonRingsDataset
from benchmark.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter

def generate_template(R, wavelength, n_index, pixel_size, h=512, w=512):
    """Generate an ideal Newton's Ring pattern."""
    y, x = np.ogrid[:h, :w]
    cy, cx = h//2, w//2
    r2 = ((x - cx)**2 + (y - cy)**2) * (pixel_size**2)
    phase = (np.pi * n_index * r2) / (wavelength * R + 1e-9)
    # I ~ cos(phi). Normalized to [0, 1]
    img = 0.5 + 0.5 * np.cos(2 * phase) # Factor 2 for reflection? 
    # Formula: I = I0 + I1 cos(4*pi*n*t/lambda) -> phase is 4*pi*n*t/lambda
    # t = r^2 / 2R
    # phase = 4*pi*n*(r^2/2R)/lambda = 2*pi*n*r^2 / (lambda*R)
    # So cos(phase) is correct.
    return img.astype(np.float32)

def template_matching_analysis(img, wavelength, n_index, pixel_size, R_candidates):
    """
    Find best R by matching with templates.
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
        
    if gray.dtype == np.uint16:
        gray = (gray / 65535.0).astype(np.float32)
    elif gray.dtype == np.uint8:
        gray = (gray / 255.0).astype(np.float32)
        
    # Resize to speed up (e.g. 128x128)
    scale = 0.25
    small_h, small_w = int(gray.shape[0]*scale), int(gray.shape[1]*scale)
    gray_small = cv2.resize(gray, (small_w, small_h))
    
    # Normalize input
    gray_small = (gray_small - np.mean(gray_small)) / (np.std(gray_small) + 1e-9)
    
    best_score = -1.0
    best_R = np.nan
    
    # Grid search over R candidates
    # We can assume center is roughly correct, so we just compute correlation coefficient
    # For template matching, we generate template at same resolution
    
    h, w = gray_small.shape
    
    for R in R_candidates:
        tmpl = generate_template(R, wavelength, n_index, pixel_size / scale, h, w)
        # Normalize template
        tmpl = (tmpl - np.mean(tmpl)) / (np.std(tmpl) + 1e-9)
        
        # Compute correlation (dot product)
        score = np.mean(gray_small * tmpl)
        
        if score > best_score:
            best_score = score
            best_R = R
            
    return best_R

def run_baseline(dataset_root, split="test", save_dir="runs/classical_template"):
    print(f"Running Template Matching Baseline on {split} set...")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    dataset = NewtonRingsDataset(dataset_root, split=split, mode="rgb")
    
    # Define search space for R (e.g. 0.2m to 1.0m)
    # Coarse search then fine search could be better, but let's do simple grid
    R_grid = np.linspace(0.1, 1.2, 50) 
    
    y_true, y_pred, domains = [], [], []
    
    for i in tqdm(range(len(dataset))):
        img, target, meta = dataset[i]
        val = template_matching_analysis(
            np.array(img),
            meta['wavelength'],
            meta['n_index'],
            meta['pixel_size'],
            R_grid
        )
        if np.isfinite(val):
            y_pred.append(val)
            y_true.append(meta['target_m'])
            domains.append(meta['domain'])
            
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    domains = np.array(domains)
    
    metrics = calculate_metrics(y_true, y_pred)
    print_metrics(metrics)
    
    # Save
    results = {
        "method": "Template Matching",
        "metrics": metrics
    }
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    plot_scatter(y_true, y_pred, domains, str(save_dir), "Template Matching")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    run_baseline(args.root, args.split)
