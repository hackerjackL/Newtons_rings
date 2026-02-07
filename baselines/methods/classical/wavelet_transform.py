
import os
import sys
import numpy as np
import cv2
import json
from tqdm import tqdm
from pathlib import Path

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
from baselines.common.dataset import NewtonRingsDataset
from benchmark.metrics import calculate_metrics, print_metrics
from benchmark.plotting import plot_scatter

def extract_radial_profile(img, center_x, center_y):
    """Extract radial mean profile from 2D image."""
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    else:
        gray = img.astype(np.float32)
        
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    r_int = r.astype(int)
    tbin = np.bincount(r_int.ravel(), gray.ravel())
    nr = np.bincount(r_int.ravel())
    profile = tbin / (nr + 1e-9)
    return profile

def morlet_wavelet(t, w=5.0):
    """Morlet wavelet."""
    return np.exp(2j * np.pi * w * t) * np.exp(-t**2 / 2.0)

def manual_cwt(sig, widths, w=5.0):
    """
    Manual implementation of Continuous Wavelet Transform (CWT) using FFT.
    This is faster and handles boundary conditions consistently.
    """
    from scipy.fft import fft, ifft, fftshift
    n = len(sig)
    n_fft = 1 << (n * 2 - 1).bit_length() # Next power of 2 for fast FFT
    sig_fft = fft(sig, n=n_fft)
    
    out = np.zeros((len(widths), n), dtype=complex)
    
    # Morlet wavelet in frequency domain is a Gaussian
    # psi_hat(omega) = pi^(-1/4) * exp(-(omega - omega0)^2 / 2)
    # Scale s: psi_hat_s(omega) = sqrt(s) * psi_hat(s * omega)
    # omega0 = 2 * pi * w
    omega0 = 2.0 * np.pi * w
    freqs = 2.0 * np.pi * np.fft.fftfreq(n_fft)
    
    for i, width in enumerate(widths):
        # Gaussian envelope in frequency domain
        window = np.exp(-0.5 * (width * freqs - omega0)**2)
        # Analytic wavelet: zero out negative frequencies
        window[n_fft//2:] = 0
        
        # Convolve in frequency domain
        res_fft = sig_fft * window * np.sqrt(width)
        res = ifft(res_fft)[:n]
        out[i, :] = res
        
    return out

def wavelet_analysis(profile, wavelength, n_index, pixel_size):
    """
    Wavelet Transform Analysis for Newton's Rings.
    Enhanced with adaptive scale search and robust pre-processing.
    """
    # 1. Coordinate transformation: r -> rho = r^2
    r = np.arange(len(profile)) * pixel_size
    rho = r**2
    
    # Re-sample to uniform rho space to linearize fringes
    n_resample = 1024
    rho_uniform = np.linspace(rho[0], rho[-1], n_resample)
    
    if len(profile) < 20: return np.nan
    
    try:
        from scipy.interpolate import interp1d
        f_interp = interp1d(rho, profile, kind='cubic', fill_value="extrapolate")
        profile_rho = f_interp(rho_uniform)
        
        # 2. Advanced Pre-processing
        from scipy.ndimage import gaussian_filter1d
        trend = gaussian_filter1d(profile_rho, sigma=n_resample // 10)
        sig = profile_rho - trend
        sig = sig / (np.std(sig) + 1e-9)
        
        # 3. Continuous Wavelet Transform (CWT)
        d_rho = rho_uniform[1] - rho_uniform[0]
        fs_rho = 1.0 / d_rho
        
        # Adaptive Widths based on expected R range
        # f_rho = n / (lambda * R)
        # s = (w * fs_rho) / f_rho = (w * fs_rho * lambda * R) / n
        w_morlet = 5.0
        R_min, R_max = 0.05, 2.5
        s_min = (w_morlet * fs_rho * wavelength * R_min) / n_index
        s_max = (w_morlet * fs_rho * wavelength * R_max) / n_index
        
        # Ensure minimum width to avoid noise
        s_min = max(s_min, 2.0)
        s_max = max(s_max, s_min * 2.0)
        
        widths = np.geomspace(s_min, s_max, 100)
        cwtmatr = manual_cwt(sig, widths, w=w_morlet)
        magnitude = np.abs(cwtmatr)
        
        # 4. Global energy detection
        global_energy = np.sum(magnitude, axis=1)
        peak_idx = np.argmax(global_energy)
        
        # Sub-pixel peak localization in log-scale
        if 0 < peak_idx < len(widths) - 1:
            y0, y1, y2 = np.log(global_energy[peak_idx-1] + 1e-12), np.log(global_energy[peak_idx] + 1e-12), np.log(global_energy[peak_idx+1] + 1e-12)
            denom = (y0 - 2*y1 + y2)
            if abs(denom) > 1e-12:
                p = (y0 - y2) / (2 * denom)
                log_widths = np.log(widths)
                best_width = np.exp(log_widths[peak_idx] + p * (log_widths[1] - log_widths[0]))
            else:
                best_width = widths[peak_idx]
        else:
            best_width = widths[peak_idx]
            
        # 5. Calculate R
        f_rho_est = (w_morlet / best_width) * fs_rho
        if f_rho_est <= 0: return np.nan
        R_est = n_index / (f_rho_est * wavelength)
        return float(R_est)
    except Exception:
        return np.nan

def run_baseline(dataset_root, split="test", save_dir="runs/classical_wavelet", mode="rgb", use_physics=True):
    print(f"Running Wavelet Baseline on {split} set (Mode: {mode}, Physics: {use_physics})...")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    dataset = NewtonRingsDataset(dataset_root, split=split, mode=mode)
    y_true, y_pred, domains = [], [], []
    
    for i in tqdm(range(len(dataset))):
        img, target, meta = dataset[i]
        
        # Determine wavelength and n_index based on use_physics
        wavelength = meta['wavelength'] if use_physics else 550e-9
        n_index = meta['n_index'] if use_physics else 1.0
        
        profile = extract_radial_profile(np.array(img), meta['center_x'], meta['center_y'])
        
        val = wavelet_analysis(
            profile, 
            wavelength, 
            n_index, 
            meta['pixel_size']
        )
        
        if np.isfinite(val) and 0.01 < val < 100:
            y_pred.append(val)
            y_true.append(meta['target_m'])
            domains.append(meta['domain'])
            
    y_true, y_pred, domains = np.array(y_true), np.array(y_pred), np.array(domains)
    if len(y_pred) == 0:
        print("No valid predictions.")
        return

    metrics = calculate_metrics(y_true, y_pred)
    print_metrics(metrics)
    
    results = {
        "method": "wavelet",
        "mode": mode,
        "use_physics": use_physics,
        "metrics": metrics
    }
    with open(save_dir / f"metrics_{mode}.json", "w") as f:
        json.dump(results, f, indent=4)
    plot_scatter(y_true, y_pred, domains, str(save_dir), f"Wavelet Analysis ({mode}, Physics={use_physics})")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--mode", default="rgb", choices=["rgb", "raw"])
    parser.add_argument("--save_dir", default="runs/classical_wavelet")
    parser.add_argument("--use_physics", action="store_true", help="Use sample-specific wavelength and n_index")
    args = parser.parse_args()
    run_baseline(args.dataset_root, args.split, args.save_dir, args.mode, args.use_physics)
