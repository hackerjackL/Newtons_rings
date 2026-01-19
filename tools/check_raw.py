#!/usr/bin/env python3
import argparse
import numpy as np
import cv2
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Verify RAW image statistics")
    parser.add_argument("image_path", type=str, help="Path to RAW PNG image")
    args = parser.parse_args()

    img_path = Path(args.image_path)
    if not img_path.exists():
        print(f"Error: File not found: {img_path}")
        return

    # Load as 16-bit
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Error: Failed to load image: {img_path}")
        return

    print(f"\n--- Analysis Report for {img_path.name} ---")
    print(f"Dimensions: {img.shape}")
    print(f"Data Type:  {img.dtype}")
    
    min_val = np.min(img)
    max_val = np.max(img)
    mean_val = np.mean(img)
    median_val = np.median(img)
    
    print(f"\nStatistics (DN):")
    print(f"  Min:    {min_val}")
    print(f"  Max:    {max_val}")
    print(f"  Mean:   {mean_val:.2f}")
    print(f"  Median: {median_val:.2f}")

    # Check for bit packing
    print(f"\nBit Depth Analysis:")
    if max_val > 4095:
        print(f"  [WARN] Max value > 4095. Likely 16-bit packed or high-bit sensor.")
    else:
        print(f"  [OK] Max value <= 4095. Consistent with 12-bit unpacked data.")

    # Histogram buckets
    print(f"\nHistogram (5 bins):")
    hist, bins = np.histogram(img, bins=5, range=(0, 65535))
    for i in range(5):
        print(f"  {int(bins[i]):5d} - {int(bins[i+1]):5d}: {hist[i]} pixels")

if __name__ == "__main__":
    main()
