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

# Add project root to path to import common modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset_utils import NewtonRingsDataset
from baselines.common.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter, plot_residuals, plot_domain_comparison
import baselines.common.gpu_utils as gpu_utils

class TorchLSFOptimizer:
    def __init__(self):
        self.device = gpu_utils.get_device()
        
    def compute_radial_profiles(self, images, centers_xy, pixel_sizes):
        """
        Compute radial profiles for a batch of images on GPU.
        """
        B, C, H, W = images.shape
        images = gpu_utils.to_tensor(images, self.device)
        if C == 3: # RGB to Gray (Max)
            images = images.max(dim=1)[0]
        
        # Create coordinate grids
        y = torch.arange(H, device=self.device).view(1, H, 1).expand(B, H, W)
        x = torch.arange(W, device=self.device).view(1, 1, W).expand(B, H, W)
        
        # Ensure centers are on device
        centers_xy = gpu_utils.to_tensor(centers_xy, self.device)
        cx = centers_xy[:, 0].view(B, 1, 1)
        cy = centers_xy[:, 1].view(B, 1, 1)
        
        # Distances from center
        r = torch.sqrt((x - cx)**2 + (y - cy)**2)
        r_int = r.long()
        
        max_r = min(H, W) // 2
        profiles = []
        
        for i in range(B):
            mask = (r_int[i] > 20) & (r_int[i] < max_r)
            valid_r = r_int[i][mask]
            valid_vals = images[i][mask]
            
            # Using bincount for fast radial averaging
            if valid_r.numel() > 0:
                s = torch.bincount(valid_r, weights=valid_vals, minlength=max_r)
                c = torch.bincount(valid_r, minlength=max_r)
                prof = s / c.clamp(min=1)
            else:
                prof = torch.zeros(max_r, device=self.device)
                
            profiles.append(prof)
            
        return torch.stack(profiles) # [B, max_r]

    def fit_batch(self, profiles, wavelengths, n_indices, pixel_sizes):
        """
        Parallel fitting of Newton's Rings model using PyTorch.
        """
        B, max_r = profiles.shape
        r = torch.arange(max_r, device=self.device).float()
        
        pixel_sizes = gpu_utils.to_tensor(pixel_sizes, self.device)
        wavelengths = gpu_utils.to_tensor(wavelengths, self.device)
        n_indices = gpu_utils.to_tensor(n_indices, self.device)
        
        r2 = (r.view(1, -1) * pixel_sizes.view(-1, 1))**2 # [B, max_r]
        
        # Optimization parameters
        R = torch.full((B, 1), 0.5, device=self.device, requires_grad=True)
        # Initialize A and B from profiles for better convergence
        with torch.no_grad():
            A_init = profiles.mean(dim=1, keepdim=True)
            B_init = (profiles.max(dim=1, keepdim=True)[0] - profiles.min(dim=1, keepdim=True)[0]) / 2.0
        A = A_init.clone().detach().requires_grad_(True)
        B_val = B_init.clone().detach().requires_grad_(True)
        phi = torch.zeros((B, 1), device=self.device, requires_grad=True)
        
        # FFT Pre-warm on r^2 domain (Identical to fft_analysis.py)
        with torch.no_grad():
            num_u = 1024
            r_idx = torch.arange(max_r, device=self.device).float()
            
            for i in range(B):
                prof = profiles[i]
                
                # Detrend
                prof_detrend = prof - prof.mean()
                
                # Resample in pixels^2 domain
                r2_max = (max_r - 1)**2
                r2_min = 10**2
                target_r2 = torch.linspace(r2_min, r2_max, num_u, device=self.device)
                target_r = torch.sqrt(target_r2)
                
                # Normalize target_r to [-1, 1] for grid_sample
                norm_r = 2 * (target_r / (max_r - 1)) - 1
                input_tensor = prof_detrend.view(1, 1, 1, -1)
                grid = torch.zeros((1, 1, num_u, 2), device=self.device)
                grid[0, 0, :, 0] = norm_r
                
                resampled = torch.nn.functional.grid_sample(input_tensor, grid, align_corners=True).view(-1)
                
                # Window and FFT
                window = torch.hann_window(num_u, device=self.device)
                signal = resampled * window
                fft_vals = torch.fft.rfft(signal)
                fft_mag = torch.abs(fft_vals)
                
                d_r2_pix = (target_r2[1] - target_r2[0]).item()
                freqs = torch.fft.rfftfreq(num_u, d=d_r2_pix)
                
                # Filter valid range (same as fft_analysis.py)
                mask = (freqs > 2.5e-5) & (freqs < 5e-4)
                if mask.sum() > 0:
                    valid_mag = fft_mag[mask]
                    valid_freqs = freqs[mask]
                    peak_idx = torch.argmax(valid_mag)
                    freq_max = valid_freqs[peak_idx].item()
                    
                    if freq_max > 0:
                        R_est = (n_indices[i].item() * (pixel_sizes[i].item()**2)) / (freq_max * wavelengths[i].item())
                        R[i] = max(0.1, min(2.0, R_est))
                    
        # Initialize phi to pi for dark center, and A/B from profile
        with torch.no_grad():
            phi.fill_(np.pi)
            A.copy_(profiles.mean(dim=1, keepdim=True))
            B_val.copy_((profiles.max(dim=1, keepdim=True)[0] - profiles.min(dim=1, keepdim=True)[0]) / 2.0)
            
        # Optimization loop (Conservative fine-tuning)
        optimizer = torch.optim.Adam([R, A, B_val, phi], lr=0.001)
        for _ in range(100):
            optimizer.zero_grad()
            # Physical model: r_m^2 = m * lambda * R / n
            # phase = (2*pi / lambda) * (r^2 * n / R) + phi
            R_clamped = R.clamp(0.05, 2.0)
            beta = (2.0 * np.pi * n_indices.view(-1, 1)) / (wavelengths.view(-1, 1) * R_clamped)
            pred = A + B_val * torch.cos(beta * r2 + phi)
            # Use Huber loss for robustness against outliers
            loss = torch.nn.functional.huber_loss(pred[:, 20:max_r], profiles[:, 20:max_r], delta=10.0)
            loss.backward()
            optimizer.step()
        
        # After optimization, ensure R is clamped
        R_final = R.detach().clamp(0.1, 2.0).cpu().numpy().flatten()
        return R_final

def run_baseline(dataset_root, split="test", save_dir="runs/classical_lsf_gpu_fix"):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    optimizer = TorchLSFOptimizer()
    
    # 1. Calibration (Disabled for pure physical evaluation)
    print("Calibration disabled for pure physical model verification.")
    calibrator = None

    # 2. Evaluation
    print(f"Running LSF-GPU on {split} set...")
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
            # Use absolute physical value (m) instead of normalized value for classical methods
            targets.append(meta['target_m'])
            doms.append(meta.get('domain', 'unknown'))
            
        imgs = torch.stack(imgs)
        centers = torch.tensor(list(zip(cxs, cys)))
        # Debug print for first batch
        if i == 0:
            print(f"Sample center: {centers[0].tolist()}, target_m: {targets[0]}")
            
        profs = optimizer.compute_radial_profiles(imgs, centers, torch.tensor(pss))
        R_raw = optimizer.fit_batch(profs, torch.tensor(wls), torch.tensor(nis), torch.tensor(pss))
        
        # No calibration
        R_calibrated = R_raw
            
        y_true.extend(targets)
        y_pred.extend(R_calibrated)
        domains.extend(doms)
        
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
        "method": "LSF (GPU Optimized)",
        "split": split,
        "overall": m_total,
        "per_domain": per_domain_metrics
    }
    
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    df_results = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred, 'domain': domains})
    df_results.to_csv(save_dir / "results.csv", index=False)
    
    plot_scatter(y_true, y_pred, domains, str(save_dir), "LSF-GPU: True vs Pred")
    plot_residuals(y_true, y_pred, domains, str(save_dir))
    plot_domain_comparison(per_domain_metrics, str(save_dir))
    
    print("\n--- LSF (GPU Optimized) Results ---")
    print_metrics(m_total)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--save_dir", type=str, default="runs/classical_lsf_gpu")
    args = parser.parse_args()
    run_baseline(args.root, args.split, args.save_dir)
