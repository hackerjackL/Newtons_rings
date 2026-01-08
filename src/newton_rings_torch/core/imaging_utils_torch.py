import torch
import torch.nn.functional as F


def safe_clip01(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)


def make_grid(h: int, w: int, pixel_size_m: float, center_xy_px, device=None):
    """
    Generate coordinate grid.
    Returns:
        xx, yy: (1, H, W) to support broadcasting against (B, 1, 1) params.
        dx_m, dy_m, r_m: (B, H, W) if center_xy_px is batched, else (1, H, W)
    """
    if device is None:
        device = torch.device("cpu")
    
    # Base grid (1, H, W)
    yy = torch.arange(0, h, dtype=torch.float64, device=device).view(1, h, 1).expand(1, h, w)
    xx = torch.arange(0, w, dtype=torch.float64, device=device).view(1, 1, w).expand(1, h, w)

    # center_xy_px can be (2,) or (B, 2)
    # If batched, reshape to (B, 1, 1)
    if isinstance(center_xy_px, torch.Tensor) and center_xy_px.ndim == 2:
        cx = center_xy_px[:, 0].view(-1, 1, 1)
        cy = center_xy_px[:, 1].view(-1, 1, 1)
    else:
        cx = float(center_xy_px[0])
        cy = float(center_xy_px[1])
    
    dx_m = (xx - cx) * pixel_size_m
    dy_m = (yy - cy) * pixel_size_m
    r_m = torch.sqrt(dx_m * dx_m + dy_m * dy_m)
    
    return xx, yy, dx_m, dy_m, r_m


def apply_illumination(img: torch.Tensor, xx: torch.Tensor, yy: torch.Tensor, vignetting_strength, gx, gy, radial) -> torch.Tensor:
    """
    Apply illumination. All params can be scalars or (B, 1, 1) tensors.
    img: (B, H, W) or (B, C, H, W) or (H, W) ...
    """
    # Ensure params are tensors for broadcasting
    def _bcast(v):
        if isinstance(v, torch.Tensor):
            return v.view(-1, 1, 1)
        return float(v)

    vig = _bcast(vignetting_strength)
    g_x = _bcast(gx)
    g_y = _bcast(gy)
    rad = _bcast(radial)

    # xx, yy are (1, H, W) or (B, H, W)
    # Normalize coords
    h, w = xx.shape[-2:]
    x_norm = (xx / max(w - 1, 1)) * 2.0 - 1.0
    y_norm = (yy / max(h - 1, 1)) * 2.0 - 1.0
    r2 = x_norm * x_norm + y_norm * y_norm

    grad = 1.0 + g_x * x_norm + g_y * y_norm + rad * r2
    grad = torch.clamp(grad, 0.2, 2.5)
    
    vign_map = 1.0 - vig * r2
    vign_map = torch.clamp(vign_map, 0.0, 1.0)
    
    scale = (grad * vign_map).to(img.dtype)
    
    # Handle image shape: (B, H, W) or (B, H, W, C) or (H, W)
    # If img is (B, H, W, 3), scale (B, H, W) needs unsqueeze
    if img.ndim == 4 and img.shape[-1] == 3: # (B, H, W, C) - not typical torch image layout but let's check usage
         # simulator usually outputs (H, W, 3) or (H, W) for single
         # For batch: (B, H, W) or (B, H, W, 3) or (B, 3, H, W)?
         # Simulator torch uses (B, H, W, 3) for RGB internally in some steps or (B, 3, H, W).
         # Let's standardize on (B, H, W) for gray and (B, H, W, 3) for RGB accumulation,
         # BUT standard Torch is (B, C, H, W).
         # Checking simulator_torch.py usage... it seems to favor H,W,C for color accum.
         scale = scale.unsqueeze(-1)
    elif img.ndim == 3 and img.shape[-1] == 3: # (H, W, C)
         scale = scale.unsqueeze(-1)
    
    return img * scale


def apply_occlusion(img: torch.Tensor, rng: torch.Generator, probability: float, num_blobs_min: int, num_blobs_max: int, radius_px_min: int, radius_px_max: int) -> torch.Tensor:
    """
    Apply occlusion. 
    Note: For true batching with different random blobs per sample, we need a robust approach.
    Current simplified batch approach: iterate per sample in batch if we want distinct blobs.
    Or vectorized blob generation if feasible.
    For now, iterate is safe and still faster than CPU.
    """
    # img: (B, H, W) or (B, H, W, C)
    device = img.device
    dtype = img.dtype
    
    B = img.shape[0] if img.ndim >= 3 else 1
    if B == 1 and img.ndim == 2:
        img = img.unsqueeze(0) # (1, H, W)

    h, w = img.shape[-3:-1] if img.ndim >= 3 else img.shape[:2]
    
    # Probability check per sample
    # We can generate all random numbers at once
    probs = torch.rand((B,), generator=rng, device=device)
    apply_mask = probs < probability
    
    if not apply_mask.any():
        return img if B > 1 else img.squeeze(0)

    # We process only samples that need occlusion
    # Vectorized blob generation is complex because num_blobs varies.
    # Hybrid: pre-generate max blobs, mask them out?
    # Or just loop over B (micro-batch size is small, e.g. 8-32). Loop is acceptable on GPU.
    
    # Coordinate grid
    yy = torch.arange(0, h, dtype=dtype, device=device).view(1, h, 1)
    xx = torch.arange(0, w, dtype=dtype, device=device).view(1, 1, w)
    
    out_img = img.clone()
    
    for b in range(B):
        if not apply_mask[b]:
            continue
            
        n_blobs = int(torch.randint(low=num_blobs_min, high=num_blobs_max + 1, size=(1,), generator=rng, device=device).item())
        if n_blobs == 0:
            continue
            
        # Generate blob params: (N, 1, 1)
        cx = torch.rand((n_blobs, 1, 1), generator=rng, device=device, dtype=dtype) * (w - 1)
        cy = torch.rand((n_blobs, 1, 1), generator=rng, device=device, dtype=dtype) * (h - 1)
        rr = torch.randint(radius_px_min, radius_px_max + 1, (n_blobs, 1, 1), generator=rng, device=device).to(dtype)
        alpha = 0.2 + 0.6 * torch.rand((n_blobs, 1, 1), generator=rng, device=device, dtype=dtype)
        
        # Dist sq: (N, H, W)
        dist_sq = (xx - cx)**2 + (yy - cy)**2
        blob_mask = dist_sq <= (rr * rr)
        
        # Combine blobs: multiplicative alpha
        # Start with ones (1, H, W)
        mask_b = torch.ones((1, h, w), device=device, dtype=dtype)
        
        # Apply blobs. For strictly correct alpha blending (product of alphas where overlap), 
        # we can scatter or loop. 
        # Given n_blobs is small (~10-50), loop or parallel reduce?
        # Parallel: create (N, H, W) alphas (1 where no blob, alpha where blob) -> prod dim=0
        
        blob_alpha_map = torch.ones((n_blobs, h, w), device=device, dtype=dtype)
        blob_alpha_map[blob_mask] = alpha.expand_as(blob_alpha_map)[blob_mask]
        
        final_mask = torch.prod(blob_alpha_map, dim=0) # (H, W)
        
        if out_img.ndim == 4: # (B, H, W, C)
            out_img[b] *= final_mask.unsqueeze(-1)
        else:
             out_img[b] *= final_mask

    if B == 1 and img.shape[0] == 1: # restore if input was single
         return out_img.squeeze(0)
         
    return out_img


def to_uint(img01: torch.Tensor, bit_depth: int, gamma: float) -> torch.Tensor:
    x = safe_clip01(img01)
    if gamma is not None and float(gamma) != 1.0:
        g = float(gamma)
        x = torch.pow(x, 1.0 / g)
    levels = int(2 ** bit_depth - 1)
    out = x * levels + 0.5
    if bit_depth > 8:
        return out.to(torch.uint16)
    return out.to(torch.uint8)
