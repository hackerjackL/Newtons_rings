import torch
import torch.nn.functional as F


def bayer_mask(pattern: str, h: int, w: int, device=None):
    pat = str(pattern or "RGGB").upper()
    if pat not in ("RGGB", "BGGR", "GRBG", "GBRG"):
        pat = "RGGB"
    # Create mask on device
    if device is None:
        device = torch.device("cpu")
        
    yy = torch.arange(0, h, dtype=torch.int64, device=device).unsqueeze(1).expand(h, w)
    xx = torch.arange(0, w, dtype=torch.int64, device=device).unsqueeze(0).expand(h, w)
    y0 = (yy % 2)
    x0 = (xx % 2)
    if pat == "RGGB":
        r = (y0 == 0) & (x0 == 0)
        g = ((y0 == 0) & (x0 == 1)) | ((y0 == 1) & (x0 == 0))
        b = (y0 == 1) & (x0 == 1)
    elif pat == "BGGR":
        b = (y0 == 0) & (x0 == 0)
        g = ((y0 == 0) & (x0 == 1)) | ((y0 == 1) & (x0 == 0))
        r = (y0 == 1) & (x0 == 1)
    elif pat == "GRBG":
        g = ((y0 == 0) & (x0 == 0)) | ((y0 == 1) & (x0 == 1))
        r = (y0 == 0) & (x0 == 1)
        b = (y0 == 1) & (x0 == 0)
    else:
        g = ((y0 == 0) & (x0 == 0)) | ((y0 == 1) & (x0 == 1))
        b = (y0 == 0) & (x0 == 1)
        r = (y0 == 1) & (x0 == 0)
    return r, g, b


def rgb_to_bayer_mosaic(rgb01: torch.Tensor, pattern: str) -> torch.Tensor:
    """
    Convert RGB to Bayer.
    rgb01: (B, H, W, 3) or (H, W, 3)
    """
    device = rgb01.device
    if rgb01.ndim == 3: # (H, W, 3)
        h, w, _ = rgb01.shape
        mr, mg, mb = bayer_mask(pattern, h, w, device=device)
        mos = torch.zeros((h, w), dtype=torch.float64, device=device)
        mos[mr] = rgb01[..., 0][mr]
        mos[mg] = rgb01[..., 1][mg]
        mos[mb] = rgb01[..., 2][mb]
        return mos
    else: # (B, H, W, 3)
        b, h, w, _ = rgb01.shape
        mr, mg, mb = bayer_mask(pattern, h, w, device=device)
        # Masks are (H, W). We need to apply per batch item? 
        # Or broadcast mask to (B, H, W).
        # Boolean indexing with broadcast mask works on flattened usually or must match dims.
        # mos[..., mask] -> if mask is (H,W), mos is (B,H,W), this works if we unsqueeze mask?
        # Actually easier to multiply: mos = r*mask_r + g*mask_g + b*mask_b
        # Since masks are disjoint, this is safe sum.
        
        mr_f = mr.to(torch.float64).unsqueeze(0)
        mg_f = mg.to(torch.float64).unsqueeze(0)
        mb_f = mb.to(torch.float64).unsqueeze(0)
        
        mos = rgb01[..., 0] * mr_f + rgb01[..., 1] * mg_f + rgb01[..., 2] * mb_f
        return mos


def demosaic_bilinear(mosaic01: torch.Tensor, pattern: str) -> torch.Tensor:
    """
    Demosaic.
    mosaic01: (B, H, W) or (H, W)
    """
    device = mosaic01.device
    orig_ndim = mosaic01.ndim
    if orig_ndim == 2:
        x = mosaic01.unsqueeze(0) # (1, H, W)
    else:
        x = mosaic01
        
    b, h, w = x.shape
    mr, mg, mb = bayer_mask(pattern, h, w, device=device)
    mr = mr.to(torch.float64).unsqueeze(0) # (1, H, W)
    mg = mg.to(torch.float64).unsqueeze(0)
    mb = mb.to(torch.float64).unsqueeze(0)
    
    # Init channels with known values
    r = x * mr
    g = x * mg
    b_ch = x * mb # avoid var name clash
    
    k = torch.tensor([[0.25, 0.5, 0.25],
                      [0.5,  1.0, 0.5 ],
                      [0.25, 0.5, 0.25]], dtype=torch.float64, device=device)
    k4 = k.view(1, 1, 3, 3)
    
    def _interp(chan_val: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # chan_val: (B, H, W)
        # mask: (1, H, W)
        img_in = chan_val.unsqueeze(1) # (B, 1, H, W)
        mask_in = mask.expand(img_in.shape[0], -1, -1, -1) # (B, 1, H, W)
        
        # Pad reflect
        img_pad = F.pad(img_in, (1, 1, 1, 1), mode="reflect")
        mask_pad = F.pad(mask_in, (1, 1, 1, 1), mode="reflect")
        
        num = F.conv2d(img_pad, k4)
        den = F.conv2d(mask_pad, k4)
        
        return (num / torch.clamp(den, min=1e-12)).squeeze(1)

    r_out = _interp(r, mr)
    g_out = _interp(g, mg)
    b_out = _interp(b_ch, mb)
    
    out = torch.stack([r_out, g_out, b_out], dim=-1) # (B, H, W, 3)
    
    if orig_ndim == 2:
        return out.squeeze(0)
    return out
