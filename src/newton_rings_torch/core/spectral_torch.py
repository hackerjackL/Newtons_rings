import torch
from typing import Dict, Tuple


def compute_coherence_length(wavelengths_m: torch.Tensor, weights: torch.Tensor) -> Dict[str, float]:
    """
    Compute coherence length.
    wavelengths_m: (N,)
    weights: (N,)
    """
    wl = wavelengths_m.to(torch.float64).reshape(-1)
    w = weights.to(torch.float64).reshape(-1)
    w_sum = float(torch.sum(w).item())
    if w_sum <= 0 or wl.numel() == 0:
        lam0 = float(wl[0].item()) if wl.numel() > 0 else 5.5e-7
        return {"center_m": lam0, "sigma_lambda_m": 0.0, "coherence_length_m": float("inf"), "fwhm_effective_m": 0.0}
    w = w / w_sum
    lam_mean = float(torch.sum(w * wl).item())
    var_lambda = float(torch.sum(w * (wl - lam_mean) ** 2).item())
    sigma_lambda = float(torch.sqrt(torch.clamp(torch.tensor(var_lambda), min=0.0)).item())
    if sigma_lambda > 1e-15:
        Lc = (lam_mean ** 2) / (2.0 * 3.141592653589793 * sigma_lambda)
    else:
        Lc = float("inf")
    fwhm_eff = 2.0 * float(torch.sqrt(torch.tensor(2.0).log() * 2.0).item()) * sigma_lambda
    return {"center_m": lam_mean, "sigma_lambda_m": sigma_lambda, "coherence_length_m": float(Lc), "fwhm_effective_m": fwhm_eff}


def coherence_decay_factor(opd_m: torch.Tensor, coherence_length_m: float, decay_model: str = "gaussian") -> torch.Tensor:
    """
    Compute visibility decay.
    opd_m: (B, H, W) or (H, W)
    coherence_length_m: scalar float
    """
    opd = opd_m.to(torch.float64)
    Lc = float(coherence_length_m)
    
    if Lc <= 0 or not torch.isfinite(torch.tensor(Lc)):
        return torch.ones_like(opd, dtype=torch.float64)
    if Lc > 1e6:
        return torch.ones_like(opd, dtype=torch.float64)
    
    if str(decay_model).lower() in ("gaussian", "gauss"):
        gamma = torch.exp(-0.5 * (opd / Lc) ** 2)
    elif str(decay_model).lower() in ("lorentzian", "lorentz", "cauchy"):
        gamma = torch.exp(-torch.abs(opd) / Lc)
    else:
        gamma = torch.exp(-0.5 * (opd / Lc) ** 2)
    return torch.clamp(gamma, 0.0, 1.0).to(torch.float64)


def broadband_interference_intensity(phase_coeff: torch.Tensor, wavelengths_m: torch.Tensor, weights: torch.Tensor, phi0, visibility, base, contrast, use_coherence_decay: bool = True, decay_model: str = "gaussian", refractive_index: float = 1.0) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute intensity. Optimized for memory by avoiding huge (B, H, W, N) tensor if possible.
    Current Torch implementation: uses broadcasting. 
    Ideally, we'd use a custom kernel or torch.compile to fuse this.
    For standard PyTorch, we can chunk if N is large, but N is usually ~20-100.
    
    We rely on torch.compile to fuse the loop if enabled.
    """
    wl = wavelengths_m.to(torch.float64).reshape(-1)
    w = weights.to(torch.float64).reshape(-1)
    
    # Broadcast params if they are tensors
    def _to_tensor(v):
        if isinstance(v, torch.Tensor):
            return v.view(-1, 1, 1).to(torch.float64)
        return float(v)

    phi0_t = _to_tensor(phi0)
    vis_t = _to_tensor(visibility)
    base_t = _to_tensor(base)
    con_t = _to_tensor(contrast)

    w_sum = float(torch.sum(w).item())
    if w_sum > 0:
        w = w / w_sum
    
    coh_info = compute_coherence_length(wl, w)
    Lc = coh_info["coherence_length_m"]
    
    opd_m = torch.abs(phase_coeff.to(torch.float64)) / (2.0 * 3.141592653589793)
    
    if use_coherence_decay and torch.isfinite(torch.tensor(Lc)) and Lc > 0:
        gamma = coherence_decay_factor(opd_m, Lc, decay_model=decay_model)
    else:
        gamma = torch.ones_like(phase_coeff, dtype=torch.float64)
    
    I_dc = base_t + con_t * 0.5
    
    # Check dims of phase_coeff
    if phase_coeff.ndim == 2:
        # Single sample case (H, W) -> (H, W, 1)
        phi = phase_coeff.to(torch.float64).unsqueeze(-1) / wl.view(1, 1, -1) + phi0_t
        # cos_terms: (H, W, N)
        cos_terms = torch.cos(phi) * w.view(1, 1, -1)
        cos_sum = torch.sum(cos_terms, dim=-1) # (H, W)
    else:
        # Batch case (B, H, W) -> (B, H, W, 1)
        if isinstance(phi0, (float, int)):
             phi = phase_coeff.to(torch.float64).unsqueeze(-1) / wl.view(1, 1, 1, -1) + phi0
        else:
             phi = phase_coeff.to(torch.float64).unsqueeze(-1) / wl.view(1, 1, 1, -1) + phi0_t.unsqueeze(-1)
             
        cos_terms = torch.cos(phi) * w.view(1, 1, 1, -1)
        cos_sum = torch.sum(cos_terms, dim=-1) # (B, H, W)

    I = I_dc + con_t * 0.5 * vis_t * gamma * cos_sum
    I = torch.clamp(I, 0.0, 1.0)
    
    meta = {"coherence_length_m": Lc, "center_wavelength_m": coh_info["center_m"], "fwhm_effective_m": coh_info["fwhm_effective_m"], "sigma_lambda_m": coh_info["sigma_lambda_m"], "decay_model": decay_model, "use_coherence_decay": use_coherence_decay}
    return I.to(torch.float64), meta


def broadband_interference_rgb(phase_coeff: torch.Tensor, wavelengths_m: torch.Tensor, weights_rgb: torch.Tensor, phi0, visibility, base, contrast, use_coherence_decay: bool = True, decay_model: str = "gaussian", refractive_index: float = 1.0) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute RGB intensity.
    phase_coeff: (B, H, W) or (H, W)
    weights_rgb: (3, N)
    """
    wl = wavelengths_m.to(torch.float64).reshape(-1)
    w_rgb = weights_rgb.to(torch.float64)
    if w_rgb.ndim == 1:
        w_rgb = w_rgb.reshape(1, -1)
        
    # Helper to broadcast params
    def _to_tensor(v):
        if isinstance(v, torch.Tensor):
            return v.view(-1, 1, 1).to(torch.float64)
        return float(v)

    phi0_t = _to_tensor(phi0)
    vis_t = _to_tensor(visibility)
    base_t = _to_tensor(base)
    con_t = _to_tensor(contrast)

    # Output shape setup
    if phase_coeff.ndim == 2:
        h, w_img = phase_coeff.shape
        # I_rgb = torch.zeros((h, w_img, 3), dtype=torch.float64, device=phase_coeff.device)
        dims_expansion = (1, 1, -1) # (H, W, N)
        wl_view = (1, 1, -1)
        phi0_ex = phi0_t
    else:
        b, h, w_img = phase_coeff.shape
        # I_rgb = torch.zeros((b, h, w_img, 3), dtype=torch.float64, device=phase_coeff.device)
        dims_expansion = (1, 1, 1, -1) # (B, H, W, N)
        wl_view = (1, 1, 1, -1)
        phi0_ex = phi0_t.unsqueeze(-1) if isinstance(phi0_t, torch.Tensor) else phi0

    w_total = torch.sum(w_rgb, dim=0)
    w_total_sum = float(torch.sum(w_total).item())
    if w_total_sum > 0:
        w_total = w_total / w_total_sum
        
    coh_info = compute_coherence_length(wl, w_total)
    Lc = coh_info["coherence_length_m"]
    
    opd_m = torch.abs(phase_coeff.to(torch.float64)) / (2.0 * 3.141592653589793)
    
    if use_coherence_decay and torch.isfinite(torch.tensor(Lc)) and Lc > 0:
        gamma = coherence_decay_factor(opd_m, Lc, decay_model=decay_model)
    else:
        gamma = torch.ones_like(phase_coeff, dtype=torch.float64)
        
    # MEMORY OPTIMIZATION: Avoid huge (B, H, W, N) tensor for phi and cos_phi.
    # Instead of creating `phi` and `cos_phi` upfront, we compute sum directly if possible.
    # But PyTorch `sum` over calculated tensor still materializes it.
    # We can use `torch.einsum` or matmul logic?
    # phi = A / wl + phi0. cos(A/wl + phi0) is non-linear. Cannot use matmul.
    #
    # However, we can perform the summation per-channel efficiently by fusing the weight multiplication.
    #
    # Or, we calculate `phi` and `cos_phi` just-in-time?
    #
    # With `torch.compile`, the following loop structure is often fused better than a giant vectorized op 
    # if it avoids intermediate memory writes.
    # But eager mode PyTorch prefers vectorization.
    #
    # Let's optimize vectorization structure:
    # Instead of `cos_phi = torch.cos(phi)` which is (B, H, W, N),
    # we can try to do the weighted sum more compactly.
    # But `cos` is elementwise.
    #
    # Current implementation:
    # phi = ... (Allocates B*H*W*N)
    # cos_phi = cos(phi) (Allocates B*H*W*N)
    # sum = sum(cos_phi * w)
    #
    # If N=100, B=8, 512x512 -> 8*512*512*100 * 8 bytes ~ 1.6 GB. Acceptable for modern GPU.
    # But if N=1000, it's 16GB.
    #
    # Strategy: Compute `cos_sum` for all channels in one pass if possible, or chunk over N?
    # Chunking over N is better for memory.
    
    # Chunk size for wavelengths
    N = wl.numel()
    chunk_size = 32 # Process 32 wavelengths at a time to keep memory low
    
    # Prepare accumulators
    if phase_coeff.ndim == 2:
        cos_sum_r = torch.zeros((h, w_img), dtype=torch.float64, device=phase_coeff.device)
        cos_sum_g = torch.zeros((h, w_img), dtype=torch.float64, device=phase_coeff.device)
        cos_sum_b = torch.zeros((h, w_img), dtype=torch.float64, device=phase_coeff.device)
    else:
        cos_sum_r = torch.zeros((b, h, w_img), dtype=torch.float64, device=phase_coeff.device)
        cos_sum_g = torch.zeros((b, h, w_img), dtype=torch.float64, device=phase_coeff.device)
        cos_sum_b = torch.zeros((b, h, w_img), dtype=torch.float64, device=phase_coeff.device)

    # Normalize weights per channel
    w_rgb_norm = torch.zeros_like(w_rgb)
    w_sums = []
    for c in range(3):
        s = torch.sum(w_rgb[c, :])
        w_sums.append(float(s.item()))
        if s > 0:
            w_rgb_norm[c, :] = w_rgb[c, :] / s
            
    # Chunked Loop
    for i in range(0, N, chunk_size):
        end = min(i + chunk_size, N)
        wl_chunk = wl[i:end]
        
        # Re-compute phi chunk (B, H, W, chunk)
        # Broadcasting logic
        phi_chunk = phase_coeff.to(torch.float64).unsqueeze(-1) / wl_chunk.view(*wl_view) + phi0_ex
        cos_chunk = torch.cos(phi_chunk)
        
        # Accumulate per channel
        # w_rgb_norm: (3, N) -> slice (3, chunk)
        w_chunk = w_rgb_norm[:, i:end] # (3, chunk)
        
        # cos_chunk: (B, H, W, chunk)
        # w_chunk[0]: (chunk) -> view
        
        cos_sum_r += torch.sum(cos_chunk * w_chunk[0].view(*wl_view), dim=-1)
        cos_sum_g += torch.sum(cos_chunk * w_chunk[1].view(*wl_view), dim=-1)
        cos_sum_b += torch.sum(cos_chunk * w_chunk[2].view(*wl_view), dim=-1)
        
        # Free memory
        del phi_chunk
        del cos_chunk

    # Combine results
    I_c_base = base_t + con_t * 0.5
    scale = con_t * 0.5 * vis_t * gamma
    
    I_r = I_c_base + scale * cos_sum_r
    I_g = I_c_base + scale * cos_sum_g
    I_b = I_c_base + scale * cos_sum_b
    
    # Apply channel gains (energy conservation)
    w_total_sum = w_total_sum + 1e-12
    g_r = w_sums[0] / w_total_sum
    g_g = w_sums[1] / w_total_sum
    g_b = w_sums[2] / w_total_sum
    
    I_rgb = torch.stack([I_r * g_r, I_g * g_g, I_b * g_b], dim=-1) # (B, H, W, 3)
    
    # Global norm
    g_max = float(torch.max(torch.sum(w_rgb, dim=1)).item())
    if g_max > 0:
        I_rgb = I_rgb / g_max
        
    I_rgb = torch.clamp(I_rgb, 0.0, 1.0)
    
    meta = {"coherence_length_m": Lc, "center_wavelength_m": coh_info["center_m"], "fwhm_effective_m": coh_info["fwhm_effective_m"], "sigma_lambda_m": coh_info["sigma_lambda_m"], "decay_model": decay_model, "use_coherence_decay": use_coherence_decay}
    return I_rgb.to(torch.float64), meta
