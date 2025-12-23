"""
Feature Extraction for Machine Learning Baselines

Extracts statistical and signal processing features from Newton's Rings images.
All features are computed from image + public constants only (no ground truth).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .radial_fit import _to_gray01, _radial_profile


def extract_radial_features(
    img: np.ndarray,
    cx: float,
    cy: float,
    r_min: int = 12,
    r_max: int = 250,
) -> np.ndarray:
    """
    Extract statistical features from radial profile.
    
    Args:
        img: Input image (any format)
        cx, cy: Center coordinates (pixels)
        r_min, r_max: Valid radius range
    
    Returns:
        Feature vector (1D array)
    """
    img01 = _to_gray01(img)
    r_px, prof = _radial_profile(img01, cx=cx, cy=cy)
    
    # Apply ROI
    r_mask = (r_px >= r_min) & (r_px <= r_max)
    r_roi = r_px[r_mask].astype(np.float64)
    prof_roi = prof[r_mask]
    
    if len(prof_roi) < 10:
        # Return zero features if insufficient data
        return np.zeros(50, dtype=np.float64)
    
    features = []
    
    # 1. Basic statistics (10 features)
    features.append(np.mean(prof_roi))  # Mean intensity
    features.append(np.std(prof_roi))   # Std intensity
    features.append(np.var(prof_roi))   # Variance
    features.append(np.min(prof_roi))   # Min
    features.append(np.max(prof_roi))   # Max
    features.append(np.median(prof_roi))  # Median
    features.append(stats.skew(prof_roi))  # Skewness
    features.append(stats.kurtosis(prof_roi))  # Kurtosis
    features.append(np.percentile(prof_roi, 25))  # Q1
    features.append(np.percentile(prof_roi, 75))   # Q3
    
    # 2. Peak detection features (5 features)
    bg = gaussian_filter1d(prof_roi, sigma=18.0, mode="nearest")
    detrended = prof_roi - bg
    smoothed = gaussian_filter1d(detrended, sigma=1.5, mode="nearest")
    
    peaks, props = find_peaks(smoothed, prominence=0.001, distance=3)
    valleys, _ = find_peaks(-smoothed, prominence=0.001, distance=3)
    
    features.append(len(peaks))  # Number of peaks
    features.append(len(valleys))  # Number of valleys
    if len(peaks) > 0:
        features.append(np.mean(props["prominences"]))  # Mean peak prominence
        features.append(np.std(r_roi[peaks]))  # Std of peak positions
    else:
        features.extend([0.0, 0.0])
    
    if len(valleys) > 0:
        features.append(np.mean(smoothed[valleys]))  # Mean valley depth
    else:
        features.append(0.0)
    
    # 3. Frequency domain features (5 features)
    if len(prof_roi) >= 32:
        fft_result = np.fft.fft(prof_roi - np.mean(prof_roi))
        power = np.abs(fft_result) ** 2
        freqs = np.fft.fftfreq(len(prof_roi))
        
        # Dominant frequency
        pos_mask = freqs > 0
        if np.any(pos_mask):
            dominant_idx = np.argmax(power[pos_mask])
            features.append(freqs[pos_mask][dominant_idx])  # Dominant frequency
            features.append(power[pos_mask][dominant_idx])  # Dominant power
        else:
            features.extend([0.0, 0.0])
        
        # Total power in positive frequencies
        features.append(np.sum(power[pos_mask]))
        
        # Spectral centroid
        if np.any(pos_mask) and np.sum(power[pos_mask]) > 0:
            features.append(np.sum(freqs[pos_mask] * power[pos_mask]) / np.sum(power[pos_mask]))
        else:
            features.append(0.0)
        
        # Spectral spread
        if np.any(pos_mask) and np.sum(power[pos_mask]) > 0:
            centroid = np.sum(freqs[pos_mask] * power[pos_mask]) / np.sum(power[pos_mask])
            spread = np.sqrt(np.sum((freqs[pos_mask] - centroid) ** 2 * power[pos_mask]) / np.sum(power[pos_mask]))
            features.append(spread)
        else:
            features.append(0.0)
    else:
        features.extend([0.0] * 5)
    
    # 4. Gradient features (5 features)
    grad = np.gradient(prof_roi)
    features.append(np.mean(np.abs(grad)))  # Mean absolute gradient
    features.append(np.std(grad))  # Std of gradient
    features.append(np.max(np.abs(grad)))  # Max gradient magnitude
    
    # Second derivative
    grad2 = np.gradient(grad)
    features.append(np.mean(np.abs(grad2)))  # Mean absolute second derivative
    features.append(np.std(grad2))  # Std of second derivative
    
    # 5. Ring spacing features (5 features)
    if len(peaks) >= 2:
        peak_positions = r_roi[peaks]
        spacings = np.diff(np.sort(peak_positions))
        features.append(np.mean(spacings))  # Mean spacing
        features.append(np.std(spacings))   # Std spacing
        features.append(np.min(spacings))   # Min spacing
        features.append(np.max(spacings))   # Max spacing
        features.append(len(spacings))      # Number of spacings
    else:
        features.extend([0.0] * 5)
    
    # 6. Texture features (10 features) - from image patches
    h, w = img01.shape
    patch_size = 32
    patches = []
    for i in range(0, h - patch_size, patch_size // 2):
        for j in range(0, w - patch_size, patch_size // 2):
            patch = img01[i:i+patch_size, j:j+patch_size]
            patches.append(patch)
    
    if len(patches) > 0:
        patch_array = np.array(patches)
        # Local binary pattern-like features
        features.append(np.mean(patch_array))  # Mean patch intensity
        features.append(np.std(patch_array))   # Std patch intensity
        
        # Contrast (std of patch means)
        patch_means = np.mean(patch_array, axis=(1, 2))
        features.append(np.std(patch_means))  # Contrast
        
        # Homogeneity (inverse of variance of patch stds)
        patch_stds = np.std(patch_array, axis=(1, 2))
        features.append(1.0 / (1.0 + np.var(patch_stds)))  # Homogeneity
        
        # Energy (squared mean)
        features.append(np.mean(patch_means ** 2))  # Energy
    else:
        features.extend([0.0] * 5)
    
    # 7. Center-based features (5 features)
    # Distance from image center
    img_center_x = w / 2.0
    img_center_y = h / 2.0
    center_offset = np.sqrt((cx - img_center_x) ** 2 + (cy - img_center_y) ** 2)
    features.append(center_offset)  # Center offset distance
    
    # Radial symmetry score
    # Compute gradient magnitude in radial direction
    yy, xx = np.indices((h, w), dtype=np.float64)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = (rr >= r_min) & (rr <= r_max)
    if np.any(mask):
        radial_grad = np.gradient(img01)[0]  # Approximate
        features.append(np.mean(np.abs(radial_grad[mask])))  # Radial gradient magnitude
    else:
        features.append(0.0)
    
    # Circularity (how circular the pattern is)
    # Use variance of radial distances at constant intensity
    if np.any(mask):
        intensities = img01[mask]
        radii = rr[mask]
        # Bin by intensity and compute std of radii
        intensity_bins = np.linspace(0, 1, 10)
        bin_stds = []
        for i in range(len(intensity_bins) - 1):
            bin_mask = (intensities >= intensity_bins[i]) & (intensities < intensity_bins[i+1])
            if np.sum(bin_mask) > 5:
                bin_stds.append(np.std(radii[bin_mask]))
        if len(bin_stds) > 0:
            features.append(np.mean(bin_stds))  # Circularity measure
        else:
            features.append(0.0)
    else:
        features.append(0.0)
    
    # Additional: mean radius in ROI
    features.append(np.mean(r_roi))  # Mean radius
    features.append(np.std(r_roi))   # Std radius
    
    # 8. Additional statistical features (5 features)
    # Coefficient of variation
    if np.mean(prof_roi) > 0:
        features.append(np.std(prof_roi) / np.mean(prof_roi))  # CV
    else:
        features.append(0.0)
    
    # Range
    features.append(np.max(prof_roi) - np.min(prof_roi))  # Range
    
    # Interquartile range
    features.append(np.percentile(prof_roi, 75) - np.percentile(prof_roi, 25))  # IQR
    
    # Entropy (approximate)
    hist, _ = np.histogram(prof_roi, bins=20)
    hist = hist / (np.sum(hist) + 1e-10)
    entropy = -np.sum(hist * np.log(hist + 1e-10))
    features.append(entropy)  # Entropy
    
    # Zero crossing rate
    zero_crossings = np.sum(np.diff(np.sign(prof_roi - np.mean(prof_roi))) != 0)
    features.append(zero_crossings / len(prof_roi))  # Zero crossing rate
    
    # Ensure we have exactly 50 features
    while len(features) < 50:
        features.append(0.0)
    
    return np.array(features[:50], dtype=np.float64)


def extract_image_features(
    img: np.ndarray,
    cx: float,
    cy: float,
    pixel_size_m: float,
    wavelength_m: float,
    refractive_index: float,
) -> np.ndarray:
    """
    Extract comprehensive feature vector for ML models.
    
    Combines radial features with physical constants.
    
    Args:
        img: Input image
        cx, cy: Center coordinates
        pixel_size_m, wavelength_m, refractive_index: Public constants
    
    Returns:
        Feature vector (55 features: 50 radial + 5 physical)
    """
    radial_feat = extract_radial_features(img, cx, cy)
    
    # Add physical constants as features
    physical_feat = np.array([
        pixel_size_m,
        wavelength_m,
        refractive_index,
        cx,  # Center x
        cy,  # Center y
    ], dtype=np.float64)
    
    return np.concatenate([radial_feat, physical_feat])

