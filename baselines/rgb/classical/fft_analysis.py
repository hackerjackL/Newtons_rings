#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from sklearn.linear_model import HuberRegressor
import torch.nn.functional as F

# Add project root to path to import common modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset_utils import NewtonRingsDataset
from baselines.common.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter, plot_residuals, plot_domain_comparison
import baselines.common.gpu_utils as gpu_utils

class TorchFFTEstimator:
    def __init__(self):
        self.device = gpu_utils.get_device()

    def compute_radial_profiles(self, images, centers_xy):
        """
        Compute radial profiles for a batch of images on GPU.
        """
        B, C, H, W = images.shape
        images = gpu_utils.to_tensor(images, self.device)
        if C == 3: images = images.max(dim=1)[0]
        
        y = torch.arange(H, device=self.device).view(1, H, 1).expand(B, H, W)
        x = torch.arange(W, device=self.device).view(1, 1, W).expand(B, H, W)
        
        centers_xy = gpu_utils.to_tensor(centers_xy, self.device)
        cx = centers_xy[:, 0].view(B, 1, 1)
        cy = centers_xy[:, 1].view(B, 1, 1)
        
        r = torch.sqrt((x - cx)**2 + (y - cy)**2)
        r_int = r.long()
        
        max_r = min(H, W) // 2
        profiles = []
        
        for i in range(B):
            mask = (r_int[i] < max_r)
            valid_r = r_int[i][mask]
            valid_vals = images[i][mask]
            
            if valid_r.numel() > 0:
                s = torch.bincount(valid_r, weights=valid_vals, minlength=max_r)
                c = torch.bincount(valid_r, minlength=max_r)
                prof = s / c.clamp(min=1)
            else:
                prof = torch.zeros(max_r, device=self.device)
            profiles.append(prof)
            
        return torch.stack(profiles)

    def estimate_batch(self, images, wavelengths, n_indices, pixel_sizes, centers_xy):
        B = images.shape[0]
        
        # 1. Compute Radial Profiles
        profiles = self.compute_radial_profiles(images, centers_xy) # [B, max_r]
        
        # 2. Resample in r^2 domain
        # We want uniform sampling in r^2.
        # r_axis = 0..max_r
        # r2_axis = r_axis^2
        # Target r2 grid: linear from r2_min to r2_max
        max_r = profiles.shape[1]
        r_idx = torch.arange(max_r, device=self.device).float()
        
        # Interpolate to uniform r^2
        # We want 1024 points
        num_points = 1024
        
        preds = []
        for i in range(B):
            prof = profiles[i]
            
            # Remove DC / Detrend (High-pass filter equivalent)
            prof = prof - prof.mean()
            
            # Create target grid in r-domain corresponding to uniform r^2
            r2_max = (max_r - 1)**2
            r2_min = 10**2 # Skip center
            target_r2 = torch.linspace(r2_min, r2_max, num_points, device=self.device)
            target_r = torch.sqrt(target_r2)
            
            # Normalize target_r to [-1, 1] for grid_sample
            # grid_sample expects coordinates in [-1, 1] mapping to [0, W-1]
            # normalized = 2 * (coord / (W-1)) - 1
            norm_r = 2 * (target_r / (max_r - 1)) - 1
            
            # Resample
            # input: (1, 1, 1, W)
            # grid: (1, 1, num_points, 2) -> (x, y). y is 0.
            input_tensor = prof.view(1, 1, 1, -1)
            grid = torch.zeros((1, 1, num_points, 2), device=self.device)
            grid[0, 0, :, 0] = norm_r
            
            resampled = F.grid_sample(input_tensor, grid, align_corners=True).view(-1)
            
            # FFT
            # Windowing to reduce leakage
            window = torch.hann_window(num_points, device=self.device)
            signal = resampled * window
            
            fft_vals = torch.fft.rfft(signal)
            fft_mag = torch.abs(fft_vals)
            
            # Frequencies
            # d_r2 = (r2_max - r2_min) / (num_points - 1)
            # freqs = k / (N * d_r2)
            d_r2 = (target_r2[1] - target_r2[0]).item()
            freqs = torch.fft.rfftfreq(num_points, d=d_r2)
            
            # Filter valid range
            mask = (freqs > 2.5e-5) & (freqs < 5e-4)
            if mask.sum() == 0:
                preds.append(np.nan)
                continue
                
            valid_mag = fft_mag[mask]
            valid_freqs = freqs[mask]
            
            peak_idx = torch.argmax(valid_mag)
            freq_max = valid_freqs[peak_idx].item()
            
            # R = (n * pixel_size^2) / (freq_max * lambda)
            # Note: r in profile was in pixels. r2 was in pixels^2.
            # Physical r2 = r2_pixels * pixel_size^2
            # Phase = 2*pi*n*r^2 / (lambda*R) = (2*pi*n*pixel_size^2 * r2_pix) / (lambda*R)
            # Freq in r2_pix domain = (n * pixel_size^2) / (lambda * R)
            # So R = (n * pixel_size^2) / (freq * lambda)
            
            if freq_max > 0:
                R_est = (n_indices[i] * (pixel_sizes[i]**2)) / (freq_max * wavelengths[i])
                preds.append(R_est)
            else:
                preds.append(np.nan)
                
        return np.array(preds)

def run_baseline(dataset_root, split="test", save_dir="runs/classical_fft_gpu"):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    estimator = TorchFFTEstimator()
    
    # 1. Calibration (Disabled for pure physical evaluation)
    print("Calibration disabled for pure physical model verification.")
    calibrator = None

    # 2. Evaluation
    print(f"Running FFT (GPU) on {split} set...")
    dataset = NewtonRingsDataset(dataset_root, split=split, mode="rgb")
    if len(dataset) == 0:
        print(f"Error: Dataset is empty for split {split}")
        return
        
    y_true, y_pred, domains = [], [], []
    batch_size = 50
    
    for i in tqdm(range(0, len(dataset), batch_size)):
        batch_end = min(i + batch_size, len(dataset))
        imgs, wls, nis, pss, cxs, cys, targets, doms = [], [], [], [], [], [], [], []
        
        for idx in range(i, batch_end):
            img, target, meta = dataset[idx]
            imgs.append(torch.from_numpy(np.array(img)).permute(2, 0, 1))
            wls.append(meta['wavelength'])
            nis.append(meta['n_index'])
            pss.append(meta['pixel_size'])
            cxs.append(meta.get('center_x', 256.0))
            cys.append(meta.get('center_y', 256.0))
            # Use absolute physical value (m)
            targets.append(meta['target_m'])
            doms.append(meta.get('domain', 'unknown'))
            
        imgs = torch.stack(imgs)
        centers = np.array(list(zip(cxs, cys)))
        
        R_raw = estimator.estimate_batch(imgs, wls, nis, pss, centers)
        
        # Handle NaNs and Calibration
        for j, val in enumerate(R_raw):
            if np.isfinite(val):
                # Clamp result to reasonable range
                val = np.clip(val, 0.1, 2.0)
                if calibrator:
                    val = calibrator.predict([[val]])[0]
                y_true.append(targets[j])
                y_pred.append(val)
                domains.append(doms[j])
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    domains = np.array(domains)

    # Metrics
    m_total = calculate_metrics(y_true, y_pred)
    unique_domains = np.unique(domains)
    per_domain_metrics = {}
    for d in unique_domains:
        mask = (domains == d)
        per_domain_metrics[d] = calculate_metrics(y_true[mask], y_pred[mask])
        
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "FFT Analysis (GPU)",
        "split": split,
        "overall": m_total,
        "per_domain": per_domain_metrics
    }
    
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    df_results = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred, 'domain': domains})
    df_results.to_csv(save_dir / "results.csv", index=False)
    
    plot_scatter(y_true, y_pred, domains, str(save_dir), "FFT Analysis: True vs Pred")
    plot_residuals(y_true, y_pred, domains, str(save_dir))
    plot_domain_comparison(per_domain_metrics, str(save_dir))
    
    print("\n--- FFT Analysis (GPU) Results ---")
    print_metrics(m_total)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--save_dir", type=str, default="runs/classical_fft_gpu")
    args = parser.parse_args()
    run_baseline(args.root, args.split, args.save_dir)
