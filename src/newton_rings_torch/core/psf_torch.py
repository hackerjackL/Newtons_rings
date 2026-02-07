import torch
import torch.nn.functional as F
import numpy as np
import torch.fft

def _gaussian_kernel_2d(sigma: torch.Tensor, radius: int = 17, device=None) -> torch.Tensor:
    """
    Generate 2D Gaussian kernels.
    sigma: (B, 1, 1) or scalar tensor
    """
    s = sigma.to(torch.float64)
    # Clamp sigma to avoid zero or negative
    s = torch.clamp(s, min=1e-3)
    
    # Use a fixed radius to avoid Graph Breaks and excessive re-compilations in torch.compile.
    # A radius of 17 (35x35 kernel) is sufficient for sigma up to ~4.25 (4*sigma).
    rad = radius
    
    x = torch.arange(-rad, rad + 1, dtype=torch.float64, device=device)
    xx, yy = torch.meshgrid(x, x, indexing="xy")
    
    # Compute Gaussian: (B, K, K)
    # Grid is (1, K, K), s is (B, 1, 1)
    grid = (xx * xx + yy * yy).unsqueeze(0)
    k = torch.exp(-grid / (2.0 * s * s))
    
    # Normalize each kernel in the batch
    k = k / torch.clamp(torch.sum(k, dim=(-1, -2), keepdim=True), min=1e-12)
    return k


def airy_kernel(radius_px: int, first_zero_radius_px: torch.Tensor, device=None) -> torch.Tensor:
    """
    Generate Airy Disk kernels.
    first_zero_radius_px: (B, 1, 1) or scalar tensor
    """
    r = int(radius_px)
    r0 = first_zero_radius_px.to(torch.float64)
    r0 = torch.clamp(r0, min=1e-3)
    
    x_range = torch.arange(-r, r + 1, dtype=torch.float64, device=device)
    yy, xx = torch.meshgrid(x_range, x_range, indexing="ij")
    
    # Calculate radial distance
    rho = torch.sqrt(xx**2 + yy**2)
    
    # Scale rho such that r0 corresponds to x = 3.8317 (first zero of J1)
    # rho is (1, K, K), r0 is (B, 1, 1)
    rho_grid = rho.unsqueeze(0)
    x_val = rho_grid * (3.8317 / r0)
    
    mask_zero = (x_val < 1e-8)
    # Avoid division by zero
    x_safe = torch.where(mask_zero, torch.ones_like(x_val), x_val)
    
    # Use torch.special.bessel_j1 (Available in Torch 1.9+)
    # This is compile-friendly in recent Torch versions.
    j1_val = torch.special.bessel_j1(x_safe)

    # Calculate pattern: I = (2 * J1(x) / x)^2
    val = (2.0 * j1_val / x_safe)
    intensity = val ** 2
    
    # Restore center peak (limit x->0 is 1.0)
    intensity = torch.where(mask_zero, torch.ones_like(intensity), intensity)
    
    # Normalize each kernel in the batch
    intensity = intensity / torch.clamp(torch.sum(intensity, dim=(-1, -2), keepdim=True), min=1e-12)
    return intensity


def apply_psf_blur(img01: torch.Tensor, sigma_px, psf_model: str, airy_first_zero_px) -> torch.Tensor:
    """
    Apply PSF blur with support for batched images and per-sample parameters.
    img01: (B, H, W) or (B, H, W, C) or (H, W) or (H, W, C)
    """
    model = str(psf_model or "gaussian").lower()
    device = img01.device
    dtype = img01.dtype
    
    # Normalize input shape to (B, C, H, W) for F.conv2d
    orig_ndim = img01.ndim
    if orig_ndim == 2: # (H, W) -> (1, 1, H, W)
        x = img01.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 3: 
        if img01.shape[-1] == 3: # (H, W, 3) -> (1, 3, H, W)
            x = img01.permute(2, 0, 1).unsqueeze(0)
        else: # (B, H, W) -> (B, 1, H, W)
            x = img01.unsqueeze(1)
    elif orig_ndim == 4: # (B, H, W, 3) -> (B, 3, H, W)
        x = img01.permute(0, 3, 1, 2)
    else:
        return img01

    batch_size = x.shape[0]
    channels = x.shape[1]

    # Prepare parameters as (B, 1, 1) tensors
    def _to_b11(val):
        t = torch.as_tensor(val, device=device, dtype=torch.float64)
        if t.ndim == 0:
            return t.view(1, 1, 1).expand(batch_size, 1, 1)
        elif t.ndim == 1:
            return t.view(-1, 1, 1)
        return t

    # Generate kernels: (B, K, K)
    if model in ("gaussian", "gauss"):
        sig = _to_b11(sigma_px)
        k = _gaussian_kernel_2d(sig, radius=17, device=device).to(dtype)
    elif model in ("airy", "airy_disk"):
        r0 = _to_b11(airy_first_zero_px)
        k = airy_kernel(25, r0, device=device).to(dtype)
    else:
        return img01

    k_h, k_w = k.shape[-2], k.shape[-1]
    
    # Per-sample kernel convolution using groups.
    # We want each image in the batch to use its corresponding kernel.
    # Reshape x to (1, B*C, H, W)
    # Reshape k to (B*C, 1, kH, kW)
    x_grouped = x.reshape(1, batch_size * channels, x.shape[2], x.shape[3])
    
    # k is (B, kH, kW). We need (B*C, 1, kH, kW).
    # Repeat k for each channel of the image.
    k_grouped = k.unsqueeze(1).repeat(1, channels, 1, 1).reshape(batch_size * channels, 1, k_h, k_w)
    
    pad_h = k_h // 2
    pad_w = k_w // 2
    
    # Reflect padding for better edges
    x_padded = F.pad(x_grouped, (pad_w, pad_w, pad_h, pad_h), mode='reflect')
    out_grouped = F.conv2d(x_padded, k_grouped, groups=batch_size * channels)
    
    # Reshape back to (B, C, H, W)
    out = out_grouped.reshape(batch_size, channels, x.shape[2], x.shape[3])
    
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
