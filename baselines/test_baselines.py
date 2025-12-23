#!/usr/bin/env python3
"""
Simple test script to verify baseline methods can be instantiated and run.
"""
import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from baselines.radial_fit import RadialFitBaseline
from baselines.hough_circles import HoughCirclesBaseline
from baselines.fft_analysis import FFTAnalysisBaseline
from baselines.least_squares_fit import LeastSquaresFitBaseline


def create_test_image(size=512):
    """Create a simple test image with concentric circles."""
    img = np.zeros((size, size), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    
    # Draw concentric circles
    for r in range(20, size // 2, 15):
        y, x = np.ogrid[:size, :size]
        mask = (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
        img[mask] = 255
    
    return img


def test_method(method, name: str):
    """Test a baseline method with a simple image."""
    print(f"\nTesting {name}...")
    
    try:
        # Create test image
        img = create_test_image(512)
        
        # Test parameters
        pixel_size_m = 3.45e-6
        wavelength_m = 5.5e-7
        refractive_index = 1.0
        
        # Run prediction
        pred = method.predict_single(
            image=img,
            pixel_size_m=pixel_size_m,
            wavelength_m=wavelength_m,
            refractive_index=refractive_index,
            index=0,
        )
        
        print(f"  [OK] Success")
        print(f"  - R_pred: {pred.pred_R_m:.6f} m")
        print(f"  - Center: ({pred.pred_center_x_px:.2f}, {pred.pred_center_y_px:.2f})")
        print(f"  - Rings detected: {len(pred.pred_ring_radii_px) if pred.pred_ring_radii_px else 0}")
        
        return True
    except Exception as e:
        print(f"  [FAIL] Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("Baseline Methods Test")
    print("=" * 60)
    
    results = {}
    
    # Test radial_fit
    results["radial_fit"] = test_method(
        RadialFitBaseline(r_min=10, r_max=250),
        "RadialFitBaseline"
    )
    
    # Test hough_circles
    try:
        results["hough_circles"] = test_method(
            HoughCirclesBaseline(min_radius=10, max_radius=250),
            "HoughCirclesBaseline"
        )
    except ImportError as e:
        print(f"\n[SKIP] HoughCirclesBaseline skipped: {e}")
        print("  Install OpenCV with: pip install opencv-python")
        results["hough_circles"] = None
    
    # Test fft_analysis
    results["fft_analysis"] = test_method(
        FFTAnalysisBaseline(r_min=10, r_max=250),
        "FFTAnalysisBaseline"
    )
    
    # Test least_squares_fit
    results["least_squares_fit"] = test_method(
        LeastSquaresFitBaseline(r_min=10, r_max=250),
        "LeastSquaresFitBaseline"
    )
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    for name, result in results.items():
        if result is True:
            print(f"  [OK] {name}: PASSED")
        elif result is False:
            print(f"  [FAIL] {name}: FAILED")
        else:
            print(f"  [SKIP] {name}: SKIPPED")
    
    all_passed = all(r is True for r in results.values() if r is not None)
    if all_passed:
        print("\n[OK] All tests passed!")
        return 0
    else:
        print("\n[WARN] Some tests failed or were skipped.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

