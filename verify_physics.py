
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), "."))

def verify_data_physics(dataset_root, output_plot="physics_verification.png"):
    manifest_path = os.path.join(dataset_root, "manifest.json")
    if not os.path.exists(manifest_path):
        print(f"Error: manifest.json not found in {dataset_root}")
        return

    # Find a sample from labels
    label_dir = os.path.join(dataset_root, "labels")
    label_files = [f for f in os.listdir(label_dir) if f.endswith("_test.jsonl")]
    if not label_files:
        print("No test label files found.")
        return
    
    with open(os.path.join(label_dir, label_files[0]), "r") as f:
        line = f.readline()
        item = json.loads(line)
    
    # Extract metadata
    img_path = os.path.join(dataset_root, item["images"]["srgb"])
    sim_params = item["sim_params"]
    R = float(sim_params["curvature_radius_m"])
    wavelength = float(sim_params["wavelength_m"])
    n_index = float(sim_params["refractive_index"])
    pixel_size = float(sim_params.get("pixel_size_m", 5e-6))
    cx = float(item.get("center_x_px", 255.5))
    cy = float(item.get("center_y_px", 255.5))
    
    print(f"Verifying Sample: {img_path}")
    print(f"Parameters: R={R:.4f}m, WL={wavelength*1e9:.1f}nm, n={n_index:.3f}")

    # Load image
    img = np.array(Image.open(img_path).convert('L')).astype(np.float32) / 255.0
    h, w = img.shape
    
    # Extract Radial Profile
    y, x = np.ogrid[:h, :w]
    r_dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    r_int = r_dist.astype(int)
    tbin = np.bincount(r_int.ravel(), img.ravel())
    nr = np.bincount(r_int.ravel())
    profile = tbin / (nr + 1e-9)
    
    # Theoretical Peaks
    # r_m^2 = m * lambda * R / n
    # r_m = sqrt(m * lambda * R / n) / pixel_size (in pixels)
    m_values = np.arange(1, 15)
    theoretical_r_px = np.sqrt(m_values * wavelength * R / n_index) / pixel_size
    
    # Plot
    plt.figure(figsize=(12, 6))
    
    # Left: Image with markers
    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.scatter([cx], [cy], c='red', marker='+', label='Center')
    # Draw circles for theoretical peaks
    for r in theoretical_r_px:
        if r < h/2:
            circle = plt.Circle((cx, cy), r, color='red', fill=False, linestyle='--', alpha=0.5)
            plt.gca().add_artist(circle)
    plt.title(f"Image with Theoretical Rings (R={R:.3f}m)")
    plt.legend()
    
    # Right: Profile with markers
    plt.subplot(1, 2, 2)
    r_axis = np.arange(len(profile))
    plt.plot(r_axis, profile, label='Observed Profile')
    for i, r in enumerate(theoretical_r_px):
        if r < len(profile):
            plt.axvline(x=r, color='red', linestyle='--', alpha=0.7, label='Theoretical Peak' if i==0 else "")
    
    plt.xlabel("Radius (pixels)")
    plt.ylabel("Intensity")
    plt.title("Radial Profile vs Physics Theory")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_plot)
    print(f"Verification plot saved to {output_plot}")

if __name__ == "__main__":
    verify_data_physics("out/benchmark_easy")
