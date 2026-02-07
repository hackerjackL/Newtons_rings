
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

def test_real_newton_rings(image_path, output_path):
    # 1. Load Image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image {image_path}")
        return
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    
    # 2. Initial Center Guess (Image Center)
    # The image has a crosshair, so the center is likely very close to the middle.
    cx, cy = w // 2, h // 2
    
    # 3. Fine-tune Center (Optimization based on Radial Symmetry)
    # We search in a small window to find the point that produces the sharpest peaks in polar space
    def get_profile_score(tx, ty):
        max_r = min(h, w) // 2
        polar = cv2.warpPolar(gray, (max_r, 360), (float(tx), float(ty)), max_r, cv2.WARP_POLAR_LINEAR)
        profile = np.mean(polar, axis=0)
        # Score = Variance of the gradient (sharpness of peaks)
        score = np.var(np.diff(profile))
        return score

    search_range = 20
    best_score = -1
    best_c = (cx, cy)
    
    print("Optimizing center detection...")
    for dx in range(-search_range, search_range + 1, 2):
        for dy in range(-search_range, search_range + 1, 2):
            score = get_profile_score(cx + dx, cy + dy)
            if score > best_score:
                best_score = score
                best_c = (cx + dx, cy + dy)
    
    cx, cy = best_c
    print(f"Detected Center: ({cx}, {cy})")
    
    # 4. Extract Final Profile at Best Center
    max_r = int(min(h, w) * 0.45)  # Use almost the full radius
    polar = cv2.warpPolar(gray, (max_r, 720), (float(cx), float(cy)), max_r, cv2.WARP_POLAR_LINEAR)
    profile = np.mean(polar, axis=0)
    
    # 5. Peak Detection
    # Robust normalization for real image
    profile = (profile - np.min(profile)) / (np.max(profile) - np.min(profile) + 1e-9)
    # Smooth to handle real image noise
    profile_smooth = cv2.GaussianBlur(profile.reshape(1, -1), (1, 15), 0).flatten()
    # Adjust prominence and distance for high-res real image
    peaks, _ = find_peaks(profile_smooth, distance=40, prominence=0.02)
    
    # 6. Visualization
    result_img = img.copy()
    
    # Draw Center
    cv2.drawMarker(result_img, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
    
    # Draw Rings
    print(f"Found {len(peaks)} rings.")
    for r_px in peaks:
        cv2.circle(result_img, (int(cx), int(cy)), int(r_px), (0, 255, 0), 2)
        cv2.putText(result_img, f"r={int(r_px)}px", (int(cx) + int(r_px), int(cy) - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # 7. Save Result
    cv2.imwrite(output_path, result_img)
    
    # Also save a diagnostic plot of the profile
    plt.figure(figsize=(10, 4))
    plt.plot(profile, alpha=0.5, label='Original Profile')
    plt.plot(profile_smooth, label='Smoothed Profile', linewidth=2)
    plt.plot(peaks, profile_smooth[peaks], "x", color='red', label='Detected Peaks')
    plt.title("Radial Profile Analysis (Real Data)")
    plt.xlabel("Radius (pixels)")
    plt.ylabel("Intensity")
    plt.legend()
    plt.savefig(output_path.replace(".jpg", "_profile.png"))
    
    print(f"Results saved to {output_path}")
    print(f"Profile plot saved to {output_path.replace('.jpg', '_profile.png')}")

if __name__ == "__main__":
    test_real_newton_rings("/home/ubuntu/workspace/Newtons_rings/test_true.jpg", "test/result_true.jpg")
