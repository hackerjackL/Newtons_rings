
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from baselines.methods.classical.fourier_transform import ftp_analysis
from baselines.methods.classical.wavelet_transform import wavelet_analysis
from baselines.methods.classical.phase_unwrapping import phase_unwrapping_analysis
from baselines.methods.classical.template_matching import template_matching_analysis
from baselines.methods.classical.hough_transform import process_single_image as hough_process

def test_all_classical_on_real_data(image_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load and Preprocess
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image {image_path}")
        return
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    print(f"Image resolution: {w}x{h}")
    
    # Physical Parameters (Assumed for Sodium Lamp + Typical Microscope)
    wavelength = 589.3e-9  # Sodium D-line
    n_index = 1.0          # Air gap
    pixel_size = 10.0e-6    # Placeholder: 10um per pixel
    cx, cy = 1240, 1210    # Center from previous detection
    
    results = {}

    print("--- Running All Classical Methods ---")

    # Method 1: Hough Transform (Polar Unwrapping)
    print("Running Hough (Polar)...")
    try:
        r_hough = hough_process((gray, wavelength, n_index, pixel_size, cx, cy))
        results['Hough (Polar)'] = r_hough
    except Exception as e:
        print(f"Hough failed: {e}")

    # Prepare Radial Profile for FTP, Wavelet, and Peak Counting
    max_r = int(min(h, w) * 0.45)
    polar = cv2.warpPolar(gray, (max_r, 720), (float(cx), float(cy)), max_r, cv2.WARP_POLAR_LINEAR)
    profile = np.mean(polar, axis=0)

    # Method 2: Fourier Transform (FTP)
    print("Running FTP...")
    try:
        r_ftp = ftp_analysis(profile, wavelength, n_index, pixel_size)
        results['Fourier (FTP)'] = r_ftp
    except Exception as e:
        print(f"FTP failed: {e}")

    # Method 3: Wavelet Analysis
    print("Running Wavelet...")
    try:
        r_wavelet = wavelet_analysis(profile, wavelength, n_index, pixel_size)
        results['Wavelet'] = r_wavelet
    except Exception as e:
        print(f"Wavelet failed: {e}")

    # Method 4: Phase Unwrapping (Peak Counting)
    print("Running Phase Unwrapping (Peak Counting)...")
    try:
        # Note: phase_unwrapping_analysis internally extracts profile if needed, 
        # but the current implementation in phase_unwrapping.py uses a different logic.
        # Let's use the actual function from the file.
        r_phase = phase_unwrapping_analysis(gray, wavelength, n_index, pixel_size)
        results['Phase Unwrapping'] = r_phase
    except Exception as e:
        print(f"Phase Unwrapping failed: {e}")

    # Method 5: Template Matching
    print("Running Template Matching...")
    try:
        # Template matching usually expects a fixed size (512x512). 
        # We crop 1024x1024 around center and resize.
        crop_size = 1024
        x1, y1 = max(0, cx - crop_size//2), max(0, cy - crop_size//2)
        x2, y2 = min(w, cx + crop_size//2), min(h, cy + crop_size//2)
        cropped = gray[int(y1):int(y2), int(x1):int(x2)]
        resized = cv2.resize(cropped, (512, 512))
        
        # New pixel size for resized image
        new_pixel_size = pixel_size * (crop_size / 512.0)
        R_candidates = np.linspace(0.1, 2.0, 50)
        r_tm = template_matching_analysis(resized, wavelength, n_index, new_pixel_size, R_candidates)
        results['Template Matching'] = r_tm
    except Exception as e:
        print(f"Template Matching failed: {e}")

    # --- Summary and Visualization ---
    print("\n--- Summary (Assumed Pixel Size: 10um) ---")
    valid_methods = []
    valid_values = []
    
    for method, val in results.items():
        status = f"{val:.4f} m" if (isinstance(val, (float, np.float32, np.float64)) and np.isfinite(val)) else "Failed"
        print(f"{method}: {status}")
        if status != "Failed":
            valid_methods.append(method)
            valid_values.append(val)

    if valid_methods:
        plt.figure(figsize=(12, 7))
        plt.bar(valid_methods, valid_values, color='skyblue', edgecolor='navy')
        plt.ylabel("Curvature Radius R (meters)")
        plt.title(f"Comparison of Classical Methods on Real Data\n(Assumed pixel_size=10um, lambda=589nm)")
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        # Add values on top of bars
        for i, v in enumerate(valid_values):
            plt.text(i, v + 0.01, f"{v:.3f}m", ha='center', fontweight='bold')
        
        plt.savefig(output_dir / "real_data_comparison_all.png")
        print(f"\nComparison plot saved to {output_dir / 'real_data_comparison_all.png'}")
    else:
        print("\nNo methods succeeded.")

if __name__ == "__main__":
    test_all_classical_on_real_data("/home/ubuntu/workspace/Newtons_rings/test_true.jpg", "test/real_all_results")
