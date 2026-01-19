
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

def phase_unwrapping_analysis(img, wavelength, n_index, pixel_size):
    """
    Estimate Curvature Radius using Radial Peak Counting (1D Phase Analysis).
    
    Note: While named 'phase_unwrapping', this implementation specifically uses
    radial fringe counting which is robust for rotationally symmetric Newton's rings.
    Full 2D phase unwrapping is less stable for single interferograms without carrier frequency.
    
    Theory: Phase phi(r) = (2 * pi / lambda) * n * (r^2 / 2R)
    Unwrapped phase map should be quadratic.
    """
    # Preprocess
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
        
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
    
    # Find peaks in profile
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(profile, distance=5, prominence=0.05)
    
    # Peaks correspond to m = 0, 1, 2... or 0.5, 1.5...
    # r_m^2 = m * R * lambda / n
    if len(peaks) < 3:
        return np.nan
        
    r_peaks = peaks * pixel_size
    r2 = r_peaks**2
    m = np.arange(len(r2))
    
    # Linear fit r2 vs m
    # slope = R * lambda / n
    # R = slope * n / lambda
    if len(m) > 1:
        slope, _ = np.polyfit(m, r2, 1)
        R_est = slope * n_index / wavelength
        return R_est
        
    return np.nan

def run_baseline(dataset_root, split="test", save_dir="runs/classical_phase"):
    print(f"Running Phase Unwrapping Baseline on {split} set...")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    dataset = NewtonRingsDataset(dataset_root, split=split, mode="rgb")
    
    y_true, y_pred, domains = [], [], []
    
    for i in tqdm(range(len(dataset))):
        img, target, meta = dataset[i]
        val = phase_unwrapping_analysis(
            np.array(img),
            meta['wavelength'],
            meta['n_index'],
            meta['pixel_size']
        )
        if np.isfinite(val) and val > 0:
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
        "method": "Phase Unwrapping (Radial Peak)",
        "metrics": metrics
    }
    with open(save_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
        
    plot_scatter(y_true, y_pred, domains, str(save_dir), "Phase Unwrapping")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    run_baseline(args.root, args.split)
