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

class TorchTemplateMatcher:
    def __init__(self):
        self.device = gpu_utils.get_device()
        # Finer grid: 1000 candidates for better resolution
        self.R_grid = torch.linspace(0.1, 2.5, 1000).to(self.device)
        self.crop_size = 384 # Larger crop to capture more rings

    def estimate_batch(self, images, wavelengths, n_indices, pixel_sizes, centers_xy):
        B, C, H, W = images.shape
        images = gpu_utils.to_tensor(images, self.device)
        if C == 3:
            images = images.max(dim=1)[0]
        elif C == 1:
            images = images.squeeze(1) # [B, H, W]
        
        # 1. Prepare crops
        crops = []
        half_crop = self.crop_size // 2
        for i in range(B):
            cx, cy = int(centers_xy[i, 0]), int(centers_xy[i, 1])
            y1, y2 = max(0, cy - half_crop), min(H, cy + half_crop)
            x1, x2 = max(0, cx - half_crop), min(W, cx + half_crop)
            
            crop = images[i, y1:y2, x1:x2]
            # Pad if crop is smaller than crop_size
            pad_y = self.crop_size - crop.shape[0]
            pad_x = self.crop_size - crop.shape[1]
            if pad_y > 0 or pad_x > 0:
                crop = F.pad(crop, (0, pad_x, 0, pad_y))
            crops.append(crop)
        
        crops = torch.stack(crops) # [B, crop_size, crop_size]
        
        # Normalize crops for NCC (Zero-mean, unit-variance)
        crops = crops - crops.mean(dim=(1, 2), keepdim=True)
        crops = crops / crops.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        
        # 2. Generate and match templates
        y = torch.arange(self.crop_size, device=self.device).float() - half_crop
        x = torch.arange(self.crop_size, device=self.device).float() - half_crop
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        r2_base = (xx**2 + yy**2).unsqueeze(0) # [1, H, W]
        
        R_est = torch.zeros(B, device=self.device)
        
        # [B, 1, 1]
        wavelengths = gpu_utils.to_tensor(wavelengths, self.device).view(B, 1, 1)
        n_indices = gpu_utils.to_tensor(n_indices, self.device).view(B, 1, 1)
        pixel_sizes = gpu_utils.to_tensor(pixel_sizes, self.device).view(B, 1, 1)
        
        best_scores = torch.full((B,), -float('inf'), device=self.device)
        
        # To avoid OOM, process R_grid in chunks
        chunk_size = 50
        for i in range(0, len(self.R_grid), chunk_size):
            R_chunk = self.R_grid[i:i+chunk_size]
            # R_view: [chunk_size, 1, 1]
            R_view = R_chunk.view(-1, 1, 1)
            
            # Physical model for each R (Broadcasting over B and chunk_size)
            # phase: [B, chunk_size, H, W]
            # (pi * n * r^2) / (lambda * R)
            # n: [B, 1, 1], r2_base: [1, H, W], lambda: [B, 1, 1], R: [chunk_size, 1, 1]
            phase = (np.pi * n_indices.unsqueeze(1) * r2_base.unsqueeze(0) * (pixel_sizes.unsqueeze(1)**2)) / (wavelengths.unsqueeze(1) * R_view.unsqueeze(0))
            templates = torch.sin(phase)**2
            
            # Normalize templates (Zero-mean, unit-variance)
            templates = templates - templates.mean(dim=(2, 3), keepdim=True)
            templates = templates / templates.std(dim=(2, 3), keepdim=True).clamp(min=1e-6)
            
            # Compute correlation (Dot product)
            # crops: [B, 1, H, W], templates: [B, chunk_size, H, W]
            scores = (crops.unsqueeze(1) * templates).mean(dim=(2, 3)) # [B, chunk_size]
            
            max_scores, max_indices = scores.max(dim=1)
            mask = max_scores > best_scores
            best_scores[mask] = max_scores[mask]
            R_est[mask] = R_chunk[max_indices[mask]]
            
        return R_est.cpu().numpy()

def run_template_baseline(dataset_root, split="test", save_dir="runs/hard", mode="rgb"):
    save_dir = Path(save_dir) / "Template_Matching"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    matcher = TorchTemplateMatcher()
    
    # 1. Calibration (Disabled for pure physical evaluation)
    print("Calibration disabled for pure physical model verification.")
    calibrator = None

    # 2. Evaluation
    print(f"Running Template Matching (GPU) on {split} set (Mode: {mode})...")
    dataset = NewtonRingsDataset(dataset_root, split=split, mode=mode)
    if len(dataset) == 0:
        print(f"Error: Dataset is empty for split {split}")
        return
        
    y_true, y_pred, domains = [], [], []
    batch_size = 20
    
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
            cxs.append(meta.get('center_x', 256.0))
            cys.append(meta.get('center_y', 256.0))
            targets.append(meta['target_m'])
            doms.append(meta.get('domain', 'unknown'))
            
        imgs = torch.stack(imgs_list)
        centers = np.array(list(zip(cxs, cys)))
        
        R_raw = matcher.estimate_batch(imgs, wls, nis, pss, centers)
        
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
        "method": "Template Matching (GPU)",
        "split": split,
        "overall": m_total,
        "per_domain": per_domain_metrics
    }
    
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    df_results = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred, 'domain': domains})
    df_results.to_csv(save_dir / "results.csv", index=False)
    
    plot_scatter(y_true, y_pred, domains, str(save_dir), "Template Matching: True vs Pred")
    plot_residuals(y_true, y_pred, domains, str(save_dir))
    plot_domain_comparison(per_domain_metrics, str(save_dir))
    
    print("\n--- Template Matching (GPU) Results ---")
    print_metrics(m_total)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--save_dir", type=str, default="runs/hard")
    parser.add_argument("--mode", type=str, default="rgb")
    args = parser.parse_args()
    run_template_baseline(args.root, args.split, args.save_dir, args.mode)
