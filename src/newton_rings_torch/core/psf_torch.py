import torch
import torch.nn.functional as F
import numpy as np
import torch.fft

def _gaussian_kernel_2d(sigma: torch.Tensor, device=None) -> torch.Tensor:
    # Use a fixed radius that is large enough for most cases, or make it dependent on sigma in a compile-friendly way
    # In torch.compile, we should avoid changing tensor sizes based on values if possible.
    # However, if we must, we can use a fixed size like 51x51 or similar.
    s = sigma.to(torch.float64)
    # Clamp sigma to avoid zero or negative
    s = torch.clamp(s, min=1e-3)
    
    # We use a fixed large enough radius for the kernel to avoid re-compiling for different sizes
    # 51x51 is usually enough for most PSFs.
    rad = 25 
    
    x = torch.arange(-rad, rad + 1, dtype=torch.float64, device=device)
    xx, yy = torch.meshgrid(x, x, indexing="xy")
    k = torch.exp(-(xx * xx + yy * yy) / (2.0 * s * s))
    k = k / torch.clamp(torch.sum(k), min=1e-12)
    return k


def airy_kernel(radius_px: int, first_zero_radius_px: torch.Tensor, device=None) -> torch.Tensor:
    # Approximate Airy disk with a Bessel-like function in Torch
    # Since scipy.special.j1 is not available in torch.compile, 
    # we use an approximation or a pre-computed table if needed.
    # For now, let's use a simpler approximation: Airy is roughly like a sinc or gaussian.
    # Or we can implement a simple Bessel J1 approximation.
    
    r = int(radius_px)
    r0 = first_zero_radius_px.to(torch.float64)
    r0 = torch.clamp(r0, min=1e-3)
    
    x_range = torch.arange(-r, r + 1, dtype=torch.float64, device=device)
    yy, xx = torch.meshgrid(x_range, x_range, indexing="ij")
    
    # Airy disk with first zero at r0 has a FWHM roughly 1.03 * lambda/D.
    # The main lobe is very Gaussian-like.
    sigma_approx = 0.42 * r0
    k = torch.exp(-(xx**2 + yy**2) / (2.0 * sigma_approx**2))
    k = k / torch.clamp(torch.sum(k), min=1e-12)
    return k


def apply_psf_blur(img01: torch.Tensor, sigma_px, psf_model: str, airy_first_zero_px) -> torch.Tensor:
    """
    Apply PSF blur. Supports Batch dimension.
    img01: (B, H, W) or (B, H, W, C) or (H, W) or (H, W, C)
    """
    model = str(psf_model or "gaussian").lower()
    device = img01.device
    dtype = img01.dtype
    
    # Normalize input shape to (B, C, H, W) for F.conv2d
    orig_ndim = img01.ndim
    if orig_ndim == 2: # (H, W)
        x = img01.unsqueeze(0).unsqueeze(0) # (1, 1, H, W)
    elif orig_ndim == 3: 
        if img01.shape[-1] == 3: # (H, W, 3) -> (1, 3, H, W)
            x = img01.permute(2, 0, 1).unsqueeze(0)
        else: # (B, H, W) -> (B, 1, H, W)
            x = img01.unsqueeze(1)
    elif orig_ndim == 4: # (B, H, W, 3) -> (B, 3, H, W)
        x = img01.permute(0, 3, 1, 2)
    else:
        return img01

    # Use tensors directly, avoid .item()
    sig = torch.as_tensor(sigma_px, device=device, dtype=torch.float64).view(-1)[0]
    r0 = torch.as_tensor(airy_first_zero_px, device=device, dtype=torch.float64).view(-1)[0]

    # Use a fixed kernel size to avoid re-compiling
    if model in ("gaussian", "gauss"):
        k = _gaussian_kernel_2d(sig, device=device).to(dtype)
    elif model in ("airy", "airy_disk"):
        k = airy_kernel(25, r0, device=device).to(dtype)
    else:
        return img01

    k_h, k_w = k.shape
    # Always use F.conv2d for compile-friendliness, unless kernel is huge.
    # For 512x512 with 51x51 kernel, F.conv2d is still very fast on GPU.
    
    # Add channel dimensions to kernel for F.conv2d: (out_channels, in_channels/groups, kH, kW)
    channels = x.shape[1]
    k_expanded = k.view(1, 1, k_h, k_w).repeat(channels, 1, 1, 1)
    
    pad_h = k_h // 2
    pad_w = k_w // 2
    
    # Reflect padding for better edges
    x_padded = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode='reflect')
    out = F.conv2d(x_padded, k_expanded, groups=channels)
    
    # Restore original shape
    if orig_ndim == 2:
        return out[0, 0]
    elif orig_ndim == 3:
        if img01.shape[-1] == 3:
            return out[0].permute(1, 2, 0)
        else:
            return out[:, 0]
    elif orig_ndim == 4:
        return out.permute(0, 2, 3, 1)
    
    return out
