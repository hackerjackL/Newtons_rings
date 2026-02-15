
import os
import sys
import numpy as np
import cv2
import json
from tqdm import tqdm
from pathlib import Path
from scipy.fft import fft, fftfreq
from scipy.interpolate import interp1d

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset import NewtonRingsDataset
from benchmark.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter

from joblib import Parallel, delayed
import torch

def extract_radial_profile(img_np, center_x, center_y):
    """Extract radial mean profile from 2D image."""
    if img_np.ndim == 3 and img_np.shape[0] < 5:
        # CHW -> HWC
        img_np = img_np.transpose(1, 2, 0)
        
    if img_np.max() <= 1.01:
        img_np = (img_np * 255).clip(0, 255).astype(np.uint8)

    if img_np.ndim == 3:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    else:
        gray = img_np.astype(np.float32)
        
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    r_int = r.astype(int)
    tbin = np.bincount(r_int.ravel(), gray.ravel())
    nr = np.bincount(r_int.ravel())
    profile = tbin / (nr + 1e-9)
    return profile

def ftp_analysis(profile, wavelength, n_index, pixel_size):
    """
    Fourier Transform Profilometry (FTP) for Newton's Rings.
    Enhanced version with robust DC suppression and adaptive peak search.
    """
    # 1. Coordinate transformation: r -> rho = r^2
    r = np.arange(len(profile)) * pixel_size
    rho = r**2
    
    # Re-sample to uniform rho space to linearize fringes
    # Increase resolution to 2048 for better FFT peak localization
    n_resample = 2048
    rho_uniform = np.linspace(rho[0], rho[-1], n_resample)
    
    if len(profile) < 20: return np.nan
    
    try:
        from scipy.interpolate import interp1d
        f_interp = interp1d(rho, profile, kind='cubic', fill_value="extrapolate")
        profile_rho = f_interp(rho_uniform)
        
        # 2. Advanced Pre-processing
        # Use high-pass filter to remove background (low-freq trend)
        from scipy.ndimage import gaussian_filter1d
        trend = gaussian_filter1d(profile_rho, sigma=n_resample // 10)
        sig = profile_rho - trend
        
        # Apply window with tapered edges
        sig = sig * np.hanning(len(sig))
        
        # 3. Fourier Transform with heavy Zero-padding
        n_fft = 16384
        F = fft(sig, n=n_fft)
        freqs = fftfreq(n_fft, rho_uniform[1] - rho_uniform[0])
        
        # 4. Adaptive Band-pass Filtering
        # Expected f_rho = n / (lambda * R)
        # We know R is roughly between 0.1 and 2.0 based on typical setup
        min_f_rho = n_index / (wavelength * 2.5) # R_max = 2.5
        max_f_rho = n_index / (wavelength * 0.05) # R_min = 0.05
        
        pos_mask = (freqs >= min_f_rho) & (freqs <= max_f_rho)
        if not np.any(pos_mask): return np.nan
        
        F_abs = np.abs(F[pos_mask])
        freqs_pos = freqs[pos_mask]
        
        # Find global peak in the band-pass region
        peak_idx = np.argmax(F_abs)
        
        # 5. Fine Peak Localization using Parabolic Interpolation on Magnitude
        if 0 < peak_idx < len(F_abs) - 1:
            # Fit to log-magnitude for Gaussian-like peaks
            y0, y1, y2 = np.log(F_abs[peak_idx-1] + 1e-12), np.log(F_abs[peak_idx] + 1e-12), np.log(F_abs[peak_idx+1] + 1e-12)
            denom = (y0 - 2*y1 + y2)
            if abs(denom) > 1e-12:
                p = (y0 - y2) / (2 * denom)
                f_rho_peak = freqs_pos[peak_idx] + p * (freqs_pos[1] - freqs_pos[0])
            else:
                f_rho_peak = freqs_pos[peak_idx]
        else:
            f_rho_peak = freqs_pos[peak_idx]
            
        # 6. Calculate R
        if f_rho_peak <= 0: return np.nan
        R_est = n_index / (f_rho_peak * wavelength)
        return float(R_est)
    except Exception:
        return np.nan

def process_single_image(img_np, wavelength, n_index, pixel_size, center_x, center_y):
    """Worker function for FTP analysis."""
    try:
        profile = extract_radial_profile(img_np, center_x, center_y)
        val = ftp_analysis(profile, wavelength, n_index, pixel_size)
        return val
    except Exception:
        return np.nan

def run_baseline(dataset_root, split="test", save_dir="runs/classical_ftp", mode="rgb", use_physics=True):
    print(f"Running FTP Baseline on {split} set (Mode: {mode}, Physics: {use_physics})...")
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
        
        if torch.is_tensor(img):
            img_np = img.detach().cpu().numpy()
        else:
            img_np = np.asarray(img)
            
        tasks.append((
            img_np,
            wavelength,
            n_index,
            meta['pixel_size'],
            meta['center_x'],
            meta['center_y']
        ))
        y_true.append(meta['target_m'])
        domains.append(meta['domain'])
        
    print(f"Processing {len(tasks)} images using joblib parallel...")
    num_workers = max(1, os.cpu_count() // 4)
    
    y_pred_all = Parallel(n_jobs=num_workers, backend="loky")(
        delayed(process_single_image)(*task) for task in tqdm(tasks, desc="FTP Analysis")
    )
    
    # Filter valid results
    final_y_true, final_y_pred, final_domains = [], [], []
    for val, t, d in zip(y_pred_all, y_true, domains):
        if np.isfinite(val) and 0.01 < val < 100:
            final_y_pred.append(val)
            final_y_true.append(t)
            final_domains.append(d)
            
    y_true, y_pred, domains = np.array(final_y_true), np.array(final_y_pred), np.array(final_domains)
    if len(y_pred) == 0:
        print("No valid predictions.")
        return

    metrics = calculate_metrics(y_true, y_pred)
    print_metrics(metrics)
    
    results = {
        "method": "ftp",
        "mode": mode,
        "use_physics": use_physics,
        "metrics": metrics
    }
    with open(save_dir / f"metrics_{mode}.json", "w") as f:
        json.dump(results, f, indent=4)
    plot_scatter(y_true, y_pred, domains, str(save_dir), f"FTP ({mode}, Physics={use_physics})")

def fourier_analysis(img, wavelength, n_index, pixel_size, center_x=None, center_y=None):
    """Convenience wrapper for FTP analysis on images."""
    if center_x is None or center_y is None:
        h, w = img.shape[:2]
        center_x, center_y = w / 2.0, h / 2.0
    
    profile = extract_radial_profile(img, center_x, center_y)
    return ftp_analysis(profile, wavelength, n_index, pixel_size)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--mode", default="rgb", choices=["rgb", "raw"])
    parser.add_argument("--save_dir", default="runs/classical_ftp")
    parser.add_argument("--use_physics", action="store_true", help="Use sample-specific wavelength and n_index")
    args = parser.parse_args()
    run_baseline(args.dataset_root, args.split, args.save_dir, args.mode, args.use_physics)
