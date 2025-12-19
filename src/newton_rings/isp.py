"""
Simple, controllable ISP pipeline for benchmark generation.

This module intentionally implements a *minimal but realistic* ISP:
- demosaic: handled in simulator (baseline bilinear)
- white balance (WB)
- color correction matrix (CCM)
- tone curve / gamma (sRGB-like)
- sharpening (unsharp mask)
- optional JPEG round-trip to simulate compression artifacts (while saving PNG)

Key requirement: all parameters must be recordable in labels for reproducibility.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def _apply_wb(rgb: np.ndarray, wb_rgb) -> np.ndarray:
    wb = np.asarray(wb_rgb, dtype=np.float64).reshape(1, 1, 3)
    return _clip01(rgb * wb)


def _apply_ccm(rgb: np.ndarray, ccm) -> np.ndarray:
    M = np.asarray(ccm, dtype=np.float64).reshape(3, 3)
    out = rgb @ M.T
    return _clip01(out)


def _tone_curve(rgb: np.ndarray, curve: str, gamma: float) -> np.ndarray:
    c = str(curve or "linear").lower()
    x = _clip01(rgb)
    if c in ("linear", "none"):
        return x
    if c in ("gamma",):
        g = float(max(gamma, 1e-6))
        return _clip01(np.power(x, 1.0 / g))
    if c in ("reinhard",):
        # simple photographic tone mapping
        return _clip01(x / (1.0 + x))
    if c in ("filmic", "hable"):
        # lightweight filmic curve (Hable-like)
        A = 0.15
        B = 0.50
        C = 0.10
        D = 0.20
        E = 0.02
        F = 0.30
        y = ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F
        return _clip01(y)
    return x


def _unsharp_mask(rgb: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    if sigma <= 0 or amount <= 0:
        return rgb
    blur = gaussian_filter(rgb, sigma=(float(sigma), float(sigma), 0.0), mode="reflect")
    out = rgb + float(amount) * (rgb - blur)
    return _clip01(out)


def _to_uint8(rgb01: np.ndarray) -> np.ndarray:
    return (_clip01(rgb01) * 255.0 + 0.5).astype(np.uint8)


@dataclass(frozen=True)
class ISPConfig:
    enable: bool = True
    tone_curve: str = "gamma"      # linear/gamma/reinhard/filmic
    gamma: float = 2.2
    sharpen_sigma_px: float = 0.0
    sharpen_amount: float = 0.0
    jpeg_roundtrip: bool = False
    jpeg_quality: int = 95


def linear_rgb_to_srgb_uint8(
    rgb01_linear: np.ndarray,
    wb_rgb,
    apply_wb: bool,
    ccm,
    apply_ccm: bool,
    isp: Optional[ISPConfig] = None,
) -> np.ndarray:
    """
    Convert linear RGB (float [0,1]) to display-ready 8-bit RGB with a simple ISP.
    """
    x = rgb01_linear.astype(np.float64, copy=False)

    if apply_wb:
        x = _apply_wb(x, wb_rgb=wb_rgb)
    if apply_ccm:
        x = _apply_ccm(x, ccm=ccm)

    if isp is None or not bool(isp.enable):
        out = _to_uint8(x)
    else:
        x = _tone_curve(x, curve=isp.tone_curve, gamma=isp.gamma)
        x = _unsharp_mask(x, sigma=isp.sharpen_sigma_px, amount=isp.sharpen_amount)
        out = _to_uint8(x)

        if bool(isp.jpeg_roundtrip):
            q = int(np.clip(int(isp.jpeg_quality), 10, 100))
            im = Image.fromarray(out, mode="RGB")
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=q, subsampling=2)
            buf.seek(0)
            out = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)

    return out


