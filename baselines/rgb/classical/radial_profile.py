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

class TorchRadialEstimator:
    def __init__(self):
        self.device = gpu_utils.get_device()
        self.R_grid = torch.linspace(0.1, 2.5, 1000).to(self.device) # 1000 candidates

    def compute_radial_profiles(self, images, centers_xy):
        """
        Compute radial profiles for a batch of images on GPU.
        """
        B, C, H, W = images.shape
        images = gpu_utils.to_tensor(images, self.device)
        if C == 3:
            images = images.max(dim=1)[0]
        elif C == 1:
            images = images.squeeze(1)
        
        y = torch.arange(H, device=self.device).view(1, H, 1).expand(B, H, W)
        x = torch.arange(W, device=self.device).view(1, 1, W).expand(B, H, W)
        
        centers_xy = gpu_utils.to_tensor(centers_xy, self.device)
        cx = centers_xy[:, 0].view(B, 1, 1)
        cy = centers_xy[:, 1].view(B, 1, 1)
        
        r = torch.sqrt((x - cx)**2 + (y - cy)**2)
        r_int = r.long()
        
        max_r = int(np.sqrt(H**2 + W**2) / 2)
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
        max_r = profiles.shape[1]
        
        # 2. High-pass Filter for profiles
        # Simple high-pass: subtract local mean
        kernel_size = 21
        pad = kernel_size // 2
        prof_padded = F.pad(profiles.unsqueeze(1), (pad, pad), mode='replicate')
        local_mean = F.avg_pool1d(prof_padded, kernel_size, stride=1)
        profiles_hp = profiles - local_mean.squeeze(1)
        
        # Normalize observed profiles for NCC
        obs = profiles_hp.unsqueeze(-1) # [B, max_r, 1]
        obs = obs - obs.mean(dim=1, keepdim=True)
        obs = obs / obs.std(dim=1, keepdim=True).clamp(min=1e-6)
        
        # 3. Generate and match theoretical profiles
        r = torch.arange(max_r, device=self.device).float()
        wavelengths = gpu_utils.to_tensor(wavelengths, self.device).view(B, 1, 1)
        n_indices = gpu_utils.to_tensor(n_indices, self.device).view(B, 1, 1)
        pixel_sizes = gpu_utils.to_tensor(pixel_sizes, self.device).view(B, 1, 1)
        
        r2 = (r.view(1, -1, 1) * pixel_sizes)**2 
        
        best_scores = torch.full((B,), -float('inf'), device=self.device)
        R_est = torch.zeros(B, device=self.device)
        
        # Process in chunks to avoid OOM
        chunk_size = 100
        for i in range(0, len(self.R_grid), chunk_size):
            R_chunk = self.R_grid[i:i+chunk_size]
            R_view = R_chunk.view(1, 1, -1)
            
            # Theoretical model
            phase = (np.pi * n_indices * r2) / (wavelengths * R_view)
            theoretical = torch.sin(phase)**2
            
            # Normalize theoretical profiles (NCC)
            theoretical = theoretical - theoretical.mean(dim=1, keepdim=True)
            theoretical = theoretical / theoretical.std(dim=1, keepdim=True).clamp(min=1e-6)
            
            # Correlation
            # obs: [B, max_r, 1], theoretical: [B, max_r, chunk_size]
            scores = (obs * theoretical).mean(dim=1) # [B, chunk_size]
            
            max_scores, max_indices = scores.max(dim=1)
            mask = max_scores > best_scores
            best_scores[mask] = max_scores[mask]
            R_est[mask] = R_chunk[max_indices[mask]]
            
        return R_est.cpu().numpy()

def run_radial_baseline(dataset_root, split="test", save_dir="runs/hard", mode="rgb"):
    save_dir = Path(save_dir) / "Radial_Profile"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    estimator = TorchRadialEstimator()
    
    # 1. Calibration (Optional)
    train_ds = NewtonRingsDataset(dataset_root, split="train", mode=mode)
    y_true_cal, y_raw_cal = [], []
    if len(train_ds) > 0:
        print("Calibrating Radial Profile...")
        cal_batch = min(100, len(train_ds))
        indices = np.random.choice(len(train_ds), cal_batch, replace=False)
        for idx in tqdm(indices):
            img, target, meta = train_ds[idx]
            if mode == "rgb":
                img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1)
            else:
                img_tensor = torch.from_numpy(np.array(img)).unsqueeze(0)
            
            imgs = img_tensor.unsqueeze(0)
            wls = [meta['wavelength']]
            nis = [meta['n_index']]
            pss = [meta['pixel_size']]
            centers = np.array([[meta.get('center_x', 255.5), meta.get('center_y', 255.5)]])
            
            R_ests = estimator.estimate_batch(imgs, wls, nis, pss, centers)
            
            y_true_cal.append(meta['target_m'])
            y_raw_cal.append(R_ests[0])

        if len(y_raw_cal) > 10:
            calibrator = HuberRegressor()
            calibrator.fit(np.array(y_raw_cal).reshape(-1, 1), np.array(y_true_cal))
        else:
            calibrator = None
    else:
        print("Warning: Empty training set, skipping calibration.")
        calibrator = None

    # 2. Evaluation
    print(f"Running Radial Profile (GPU) on {split} set (Mode: {mode})...")
    dataset = NewtonRingsDataset(dataset_root, split=split, mode=mode)
    y_true, y_pred, domains = [], [], []
    batch_size = 50
    
    for i in tqdm(range(0, len(dataset), batch_size)):
        batch_end = min(i + batch_size, len(dataset))
        imgs_list, wls, nis, pss, cxs, cys, targets, doms = [], [], [], [], [], [], [], []
        
        for idx in range(i, batch_end):
            img, target, meta = dataset[idx]
            if mode == "rgb":
                img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1)
            else:
                img_tensor = torch.from_numpy(np.array(img)).unsqueeze(0)
            
            imgs_list.append(img_tensor)
            wls.append(meta['wavelength'])
            nis.append(meta['n_index'])
            pss.append(meta['pixel_size'])
            cxs.append(meta.get('center_x', 255.5))
            cys.append(meta.get('center_y', 255.5))
            targets.append(meta['target_m'])
            doms.append(meta.get('domain', 'unknown'))
            
        imgs = torch.stack(imgs_list)
        centers = np.array(list(zip(cxs, cys)))
        
        R_raw = estimator.estimate_batch(imgs, wls, nis, pss, centers)
        
        if calibrator:
            R_calibrated = calibrator.predict(R_raw.reshape(-1, 1))
        else:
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
        "method": "Radial Profile (GPU)",
        "split": split,
        "overall": m_total,
        "per_domain": per_domain_metrics
    }
    
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    df_results = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred, 'domain': domains})
    df_results.to_csv(save_dir / "results.csv", index=False)
    
    plot_scatter(y_true, y_pred, domains, str(save_dir), "Radial Profile: True vs Pred")
    plot_residuals(y_true, y_pred, domains, str(save_dir))
    plot_domain_comparison(per_domain_metrics, str(save_dir))
    
    print("\n--- Radial Profile (GPU) Results ---")
    print_metrics(m_total)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--save_dir", type=str, default="runs/hard")
    parser.add_argument("--mode", type=str, default="rgb")
    args = parser.parse_args()
    run_radial_baseline(args.root, args.split, args.save_dir, args.mode)
