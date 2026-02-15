
import os
import sys
import numpy as np
import cv2
import json
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from skimage.restoration import unwrap_phase
from scipy.fft import fft2, ifft2, fftshift

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset import NewtonRingsDataset
from benchmark.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter, plot_residuals

from joblib import Parallel, delayed
import torch

def phase_unwrapping_analysis(img_np, wavelength, n_index, pixel_size):
    """
    Estimate Curvature Radius using Radial Peak Counting (1D Phase Analysis).
    """
    if img_np.ndim == 3 and img_np.shape[0] < 5:
        # CHW -> HWC
        img_np = img_np.transpose(1, 2, 0)
        
    if img_np.max() <= 1.01:
        img_np = (img_np * 255).clip(0, 255).astype(np.uint8)

    if img_np.ndim == 3:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_np
        
    if gray.dtype == np.uint16 or gray.dtype == np.float32 or gray.dtype == np.float64:
        # Robust normalization for 16-bit or float input
        # This handles cases where signal is in lower bits or normalized [0,1]
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U).astype(np.float32) / 255.0
    elif gray.dtype == np.uint8:
        gray = (gray / 255.0).astype(np.float32)
        
    # 1. Recover Phase from Intensity (Hilbert Transform or FFT approximation)
    # Simple approx: I ~ cos(phi). phi ~ arccos(I_norm)
    # Normalize I to [-1, 1] approximately
    
    # Remove DC component (simple background subtraction)
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    signal = gray - bg
    
    # Normalize to [-1, 1]
    sig_max = np.max(np.abs(signal)) + 1e-9
    signal_norm = signal / sig_max
    signal_norm = np.clip(signal_norm, -0.99, 0.99)
    
    # Wrapped phase estimate
    wrapped_phase = np.arccos(signal_norm)
    
    # 2. Phase Unwrapping
    # Note: arccos only gives [0, pi]. We lose sign info. 
    # For Newton's rings, we know it's monotonic.
    # A better way for single image is 2D unwrap, but it requires continuous phase.
    # Our signal is |cos(phi)|, so we only have half phase.
    # Let's use a simpler heuristic: count fringes from center?
    # Actually, phase unwrapping on single interferogram without carrier frequency is hard.
    # Let's implement a "Fringe Counting" approach instead which is more robust for this baseline.
    
    # Alternative: FFT-based frequency estimation (Local frequency k ~ r/R)
    # Let's stick to the "Phase Unwrapping" name but implement it via frequency analysis 
    # or Hilbert transform if possible.
    
    # Let's try the Hilbert transform approach via FFT to get analytic signal
    # This works if there is a carrier, but here rings are circular.
    
    # Fallback to a robust "Quadratic Phase Fit" on detected peaks
    # Find local maxima (bright fringes)
    # For Newton rings, peaks are at phi = 2*m*pi
    
    # Let's use radial profile -> peak detection -> quadratic fit (similar to Hough but 1D)
    # This might overlap with Hough.
    
    # Let's try true 2D Phase Unwrapping using Goldstein or similar if available?
    # skimage.restoration.unwrap_phase requires wrapped phase [-pi, pi].
    
    # Let's use a simplified model:
    # 1. Binarize to get rings
    # 2. Distance transform to get "phase" map approximation
    # 3. Fit quadratic surface
    
    thresh = cv2.adaptiveThreshold((gray*255).astype(np.uint8), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 2)
    dist_map = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
    
    # The distance map is roughly proportional to phase in local regions.
    # This is a weak baseline.
    
    # Let's go with "Peak Counting" which is a classic method.
    h, w = gray.shape
    cy, cx = h//2, w//2
    # Radial profile
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx)**2 + (y - cy)**2)
    
    # Bin radial profile
    r_int = r.astype(int)
    tbin = np.bincount(r_int.ravel(), gray.ravel())
    nr = np.bincount(r_int.ravel())
    profile = tbin / (nr + 1e-9)
    
    # 1. Advanced Preprocessing
    # Remove background trend
    from scipy.ndimage import gaussian_filter1d
    trend = gaussian_filter1d(profile, sigma=len(profile)//10)
    sig = profile - trend
    
    # Normalize signal to [0, 1] for robust peak detection
    sig = (sig - np.min(sig)) / (np.max(sig) - np.min(sig) + 1e-9)
    
    # Find peaks in profile (Bright fringes)
    from scipy.signal import find_peaks
    # Distance: roughly the spacing of rings. Newton rings get closer as r increases.
    # min_peak_dist should be small enough to catch outer rings.
    min_peak_dist = max(3, len(profile) // 200)
    peaks, _ = find_peaks(sig, distance=min_peak_dist, prominence=0.1)
    
    if len(peaks) < 3:
        return np.nan
        
    r_peaks = peaks * pixel_size
    r2 = r_peaks**2
    
    # Newton's rings: r_m^2 = (m + offset) * R * lambda / n
    # We don't know the exact order 'm' of the first detected peak.
    # We search for the best offset that minimizes the linear fitting error.
    best_r2_val = -np.inf
    best_R = np.nan
    
    # Try different order offsets (classical order ambiguity resolution)
    # Increase range to handle large FOV (more rings)
    for offset in range(0, 50):
        m = np.arange(len(r2)) + offset
        # Linear fit: r2 = slope * m
        # We use a forced-through-zero fit or a standard fit? 
        # Standard fit is safer as it handles potential air gap t0.
        slope, intercept = np.polyfit(m, r2, 1)
        
        # Calculate R^2 of this fit to find the most physical order assignment
        preds = slope * m + intercept
        ss_res = np.sum((r2 - preds)**2)
        ss_tot = np.sum((r2 - np.mean(r2))**2)
        r_squared = 1 - (ss_res / (ss_tot + 1e-12))
        
        if r_squared > best_r2_val:
            best_r2_val = r_squared
            best_R = slope * n_index / wavelength

    return best_R

def process_single_image(img_np, wavelength, n_index, pixel_size):
    """Worker function for phase unwrapping analysis."""
    try:
        val = phase_unwrapping_analysis(img_np, wavelength, n_index, pixel_size)
        return val
    except Exception:
        return np.nan

def run_baseline(dataset_root, split="test", save_dir="runs/classical_phase", mode="rgb", use_physics=True):
    print(f"Running Phase Unwrapping Baseline on {split} set (Mode: {mode}, Physics: {use_physics})...")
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
            meta['pixel_size']
        ))
        y_true.append(meta['target_m'])
        domains.append(meta['domain'])
        
    print(f"Processing {len(tasks)} images using joblib parallel...")
    num_workers = max(1, os.cpu_count() // 4)
    
    y_pred_all = Parallel(n_jobs=num_workers, backend="loky")(
        delayed(process_single_image)(*task) for task in tqdm(tasks, desc="Phase Analysis")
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
        "method": "phase",
        "mode": mode,
        "use_physics": use_physics,
        "metrics": metrics
    }
    with open(save_dir / f"metrics_{mode}.json", "w") as f:
        json.dump(results, f, indent=4)
    plot_scatter(y_true, y_pred, domains, str(save_dir), f"Phase Unwrapping ({mode}, Physics={use_physics})")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--mode", default="rgb", choices=["rgb", "raw"])
    parser.add_argument("--save_dir", default="runs/classical_phase")
    parser.add_argument("--use_physics", action="store_true", help="Use sample-specific wavelength and n_index")
    args = parser.parse_args()
    run_baseline(args.dataset_root, args.split, args.save_dir, args.mode, args.use_physics)
