import torch
from typing import Union


def safe_clip01(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)


def _bcast(img01: torch.Tensor, v: Union[float, torch.Tensor]) -> torch.Tensor:
    a = torch.as_tensor(v, dtype=torch.float64, device=img01.device)
    # Scalar
    if a.ndim == 0:
        return a.expand_as(img01).to(torch.float64)
    
    # Broadcast rules for (B, H, W, C) or (B, C, H, W) or (H, W, C) or (H, W)
    # v might be (B,) or (B, 1, 1) or (3,) or (B, 3, 1, 1) etc.
    
    # Simple case: v is scalar tensor
    if a.numel() == 1:
        return a.view(*([1]*img01.ndim)).expand_as(img01).to(torch.float64)
    
    # If v is (B,), reshape to (B, 1, 1) or (B, 1, 1, 1)
    if a.ndim == 1 and img01.ndim >= 3 and a.shape[0] == img01.shape[0]:
        # Batch dimension match
        target_shape = [a.shape[0]] + [1] * (img01.ndim - 1)
        return a.view(*target_shape).expand_as(img01).to(torch.float64)

    # If v is (3,) for channels
    if a.shape == (3,):
        if img01.ndim == 3 and img01.shape[-1] == 3: # (H, W, 3)
            return a.view(1, 1, 3).expand_as(img01).to(torch.float64)
        if img01.ndim == 4 and img01.shape[-1] == 3: # (B, H, W, 3)
            return a.view(1, 1, 1, 3).expand_as(img01).to(torch.float64)
        if img01.ndim == 4 and img01.shape[1] == 3: # (B, 3, H, W)
            return a.view(1, 3, 1, 1).expand_as(img01).to(torch.float64)
            
    # Generic expand
    return a.expand_as(img01).to(torch.float64)


def apply_camera_noise(img01: torch.Tensor, rng: torch.Generator, photons_per_pixel: Union[float, torch.Tensor], read_noise_e: Union[float, torch.Tensor], dark_offset: Union[float, torch.Tensor], saturation_level: Union[float, torch.Tensor]) -> torch.Tensor:
    x = safe_clip01(img01.to(torch.float64))
    x = safe_clip01(x + _bcast(x, dark_offset))
    x = torch.minimum(x, _bcast(x, saturation_level))
    ppp = _bcast(x, photons_per_pixel)
    lam = torch.clamp(x * ppp, 0.0, 1e9)
    shot = torch.poisson(lam, generator=rng) / torch.clamp(ppp, min=1e-12)
    rne = _bcast(x, read_noise_e)
    
    # Avoid .item() with torch.where
    noise_sigma = rne / torch.clamp(ppp, min=1e-12)
    gauss_noise = torch.normal(mean=0.0, std=torch.clamp(noise_sigma, min=1e-12), generator=rng).to(torch.float64)
    shot = torch.where(rne > 0.0, shot + gauss_noise, shot)
    
    return safe_clip01(shot)


def apply_sensor_physics_dn(img01: torch.Tensor, rng: torch.Generator, exposure_e_at_1: Union[float, torch.Tensor], read_noise_e: Union[float, torch.Tensor], dark_offset_frac: Union[float, torch.Tensor], full_well_e: Union[float, torch.Tensor], saturation_level: Union[float, torch.Tensor], gain_e_per_dn: Union[float, torch.Tensor], black_level_dn: Union[float, torch.Tensor], adc_bit_depth: Union[int, torch.Tensor]) -> torch.Tensor:
    x = torch.clamp(img01.to(torch.float64), min=0.0)
    
    # Helper for batch-aware params
    exp_e = _bcast(x, exposure_e_at_1)
    rn = _bcast(x, read_noise_e)
    doff = _bcast(x, dark_offset_frac)
    fw = _bcast(x, full_well_e)
    sat_lvl = _bcast(x, saturation_level)
    gain = _bcast(x, gain_e_per_dn)
    bl = _bcast(x, black_level_dn)
    
    # Bit depth handling - use tensor operations
    if isinstance(adc_bit_depth, torch.Tensor):
         depth = adc_bit_depth.to(torch.float64).view(-1)[0]
    else:
         depth = torch.tensor(float(adc_bit_depth), device=img01.device)
    
    depth = torch.clamp(depth, 8.0, 16.0)
    max_dn = (2.0 ** depth) - 1.0
    
    gain = torch.clamp(gain, min=1e-6)
    fw = torch.clamp(fw, min=1.0)
    sat_e = fw * torch.clamp(sat_lvl, 0.0, 1.0)
    sat_e = torch.clamp(sat_e, min=1.0)
    exp_e = torch.clamp(exp_e, min=1.0)
    
    e_mean = x * exp_e
    e_mean = e_mean + torch.clamp(doff, 0.0, 1.0) * sat_e
    e_mean = torch.minimum(e_mean, sat_e)
    
    e_noisy = torch.poisson(torch.clamp(e_mean, 0.0, 1e12), generator=rng).to(torch.float64)
    
    # Avoid .item()
    rn_noise = torch.normal(mean=0.0, std=torch.clamp(rn, min=1e-12), generator=rng).to(torch.float64)
    e_noisy = torch.where(rn > 0.0, e_noisy + rn_noise, e_noisy)
        
    e_noisy = torch.minimum(e_noisy, sat_e)
    dn = e_noisy / gain + bl
    dn_q = torch.clamp(torch.round(dn), 0.0, max_dn).to(torch.uint16)
    return dn_q
