from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .base import Prediction
from .radial_fit import _to_gray01, _radial_profile, _estimate_R_from_radii


def _compute_radial_power_spectrum(
    img01: np.ndarray,
    cx: float,
    cy: float,
    r_min: int,
    r_max: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute radial power spectrum using FFT.
    
    Returns:
        frequencies: Spatial frequencies (1/pixel)
        power: Power spectrum values
    """
    h, w = img01.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    
    # Compute radial distance from center
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    
    # Create mask for valid radius range
    mask = (rr >= r_min) & (rr <= r_max)
    
    # Extract radial profile
    r_px, prof = _radial_profile(img01, cx=cx, cy=cy)
    
    # Apply ROI
    r_mask = (r_px >= r_min) & (r_px <= r_max)
    r_roi = r_px[r_mask]
    prof_roi = prof[r_mask]
    
    if len(prof_roi) < 32:  # Need sufficient samples for FFT
        return np.array([]), np.array([])
    
    # Remove DC component and detrend
    prof_detrend = prof_roi - np.mean(prof_roi)
    
    # Apply window to reduce edge effects (Hanning window)
    window = np.hanning(len(prof_detrend))
    prof_windowed = prof_detrend * window
    
    # Compute FFT
    fft_result = np.fft.fft(prof_windowed)
    power = np.abs(fft_result) ** 2
    
    # Compute spatial frequencies (cycles per pixel)
    # The fundamental frequency corresponds to the ring spacing
    freqs = np.fft.fftfreq(len(prof_windowed))
    freqs = np.fft.fftshift(freqs)
    power = np.fft.fftshift(power)
    
    # Only keep positive frequencies
    pos_mask = freqs > 0
    freqs = freqs[pos_mask]
    power = power[pos_mask]
    
    return freqs, power


def _detect_ring_spacing_from_spectrum(
    freqs: np.ndarray,
    power: np.ndarray,
    r_min: int,
    r_max: int,
    *,
    min_prominence: float = 0.1,
) -> float:
    """
    Detect ring spacing from power spectrum peak.
    
    Returns:
        ring_spacing_px: Estimated spacing between consecutive rings (pixels)
    """
    if len(power) == 0:
        return float("nan")
    
    # Find dominant peak (excluding DC)
    # The peak frequency corresponds to the ring spacing
    peaks, properties = find_peaks(
        power,
        prominence=float(min_prominence) * np.max(power),
        distance=max(1, len(power) // 20),
    )
    
    if len(peaks) == 0:
        # Fallback: use maximum power frequency
        peak_idx = np.argmax(power)
    else:
        # Use the peak with highest power
        peak_powers = power[peaks]
        best_peak_idx = np.argmax(peak_powers)
        peak_idx = peaks[best_peak_idx]
    
    # Convert frequency to ring spacing
    freq_peak = freqs[peak_idx]
    if freq_peak <= 0:
        return float("nan")
    
    # Ring spacing in pixels = 1 / frequency
    ring_spacing_px = 1.0 / float(freq_peak)
    
    return ring_spacing_px


@dataclass
class FFTAnalysisBaseline:
    """
    FFT-based frequency domain analysis baseline:
    - Computes radial power spectrum using FFT
    - Detects ring spacing from dominant frequency
    - Estimates ring radii from spacing
    - Estimates R from ring radii using r^2 vs m linear fit
    """

    r_min: int = 12
    r_max: int = 240
    k_fit: int = 15
    center_search: bool = True
    center_search_max_abs_px: int = 24
    center_search_step_px: int = 2
    spectrum_prominence: float = 0.1  # Minimum prominence for peak detection
    max_rings: int = 25  # Maximum number of rings to estimate
    t4_match_tol_px: float = 2.0

    @property
    def name(self) -> str:
        return "fft_analysis"

    def predict_single(
        self,
        *,
        image: np.ndarray,
        pixel_size_m: float,
        wavelength_m: float,
        refractive_index: float,
        index: int,
    ) -> Prediction:
        img = np.asarray(image)
        img01 = _to_gray01(img)
        
        # RAW mosaic artifacts: mild blur
        if img.ndim == 2 and img.dtype == np.uint16:
            img01 = gaussian_filter1d(img01, sigma=0.7, mode="nearest")

        h, w = img01.shape
        cx0 = (w - 1) / 2.0
        cy0 = (h - 1) / 2.0

        # Center search (similar to radial_fit)
        cx, cy = cx0, cy0
        if bool(self.center_search):
            best_score = -1e18
            best_xy = (cx0, cy0)
            R = int(max(0, self.center_search_max_abs_px))
            step = int(max(1, self.center_search_step_px))
            
            for dy in range(-R, R + 1, step):
                for dx in range(-R, R + 1, step):
                    tx = cx0 + float(dx)
                    ty = cy0 + float(dy)
                    if tx < 1 or ty < 1 or tx > (w - 2) or ty > (h - 2):
                        continue
                    
                    # Score by power spectrum energy
                    freqs, power = _compute_radial_power_spectrum(
                        img01, tx, ty, r_min=int(self.r_min), r_max=int(self.r_max)
                    )
                    if len(power) > 0:
                        score = float(np.sum(power))
                        if score > best_score:
                            best_score = score
                            best_xy = (tx, ty)
            
            cx, cy = best_xy

        # Compute power spectrum
        freqs, power = _compute_radial_power_spectrum(
            img01, cx, cy, r_min=int(self.r_min), r_max=int(self.r_max)
        )

        if len(power) == 0:
            return Prediction(
                index=int(index),
                pred_R_m=float("nan"),
                pred_center_x_px=float(cx),
                pred_center_y_px=float(cy),
                pred_ring_radii_px=[],
                t4_match_tol_px=float(self.t4_match_tol_px),
            )

        # Detect ring spacing from spectrum
        ring_spacing_px = _detect_ring_spacing_from_spectrum(
            freqs,
            power,
            r_min=int(self.r_min),
            r_max=int(self.r_max),
            min_prominence=float(self.spectrum_prominence),
        )

        if not np.isfinite(ring_spacing_px) or ring_spacing_px <= 0:
            return Prediction(
                index=int(index),
                pred_R_m=float("nan"),
                pred_center_x_px=float(cx),
                pred_center_y_px=float(cy),
                pred_ring_radii_px=[],
                t4_match_tol_px=float(self.t4_match_tol_px),
            )

        # Estimate ring radii from spacing
        # Assuming rings start at approximately r_min and are evenly spaced
        n_rings = min(int(self.max_rings), int((self.r_max - self.r_min) / ring_spacing_px))
        if n_rings < 3:
            return Prediction(
                index=int(index),
                pred_R_m=float("nan"),
                pred_center_x_px=float(cx),
                pred_center_y_px=float(cy),
                pred_ring_radii_px=[],
                t4_match_tol_px=float(self.t4_match_tol_px),
            )

        # Generate ring radii estimates
        radii_px = np.array([
            float(self.r_min) + i * ring_spacing_px
            for i in range(n_rings)
        ])

        # Estimate R from radii
        R_pred = _estimate_R_from_radii(
            radii_px,
            pixel_size_m=float(pixel_size_m),
            wavelength_m=float(wavelength_m),
            refractive_index=float(refractive_index),
            k_fit=int(self.k_fit),
        )

        if not np.isfinite(R_pred):
            R_pred = float("nan")

        return Prediction(
            index=int(index),
            pred_R_m=float(R_pred),
            pred_center_x_px=float(cx),
            pred_center_y_px=float(cy),
            pred_ring_radii_px=[float(r) for r in radii_px.tolist()],
            t4_match_tol_px=float(self.t4_match_tol_px),
        )

