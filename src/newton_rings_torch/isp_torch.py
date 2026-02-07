import torch
import torch.nn.functional as F
from dataclasses import dataclass
import io
from PIL import Image
import numpy as np


def _clip01(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)


def _apply_wb(rgb: torch.Tensor, wb_rgb) -> torch.Tensor:
    # rgb: (B, H, W, 3) or (H, W, 3)
    wb = torch.as_tensor(wb_rgb, dtype=torch.float64, device=rgb.device)
    if wb.ndim == 1:
        wb = wb.view(1, 1, 3)
    elif wb.ndim == 2: # (B, 3)
        wb = wb.view(-1, 1, 1, 3)
    return _clip01(rgb * wb)


def _apply_ccm(rgb: torch.Tensor, ccm) -> torch.Tensor:
    # rgb: (..., 3)
    # ccm: (3, 3) or (B, 3, 3)
    M = torch.as_tensor(ccm, dtype=torch.float64, device=rgb.device)
    if M.ndim == 2:
        M = M.view(3, 3)
        # (..., 3) @ (3, 3).T -> (..., 3)
        out = torch.matmul(rgb, M.T)
    else:
        # Batched CCM: (B, 3, 3)
        # rgb: (B, H, W, 3)
        # We need (B, H, W, 3) @ (B, 3, 3).T ? 
        # matmul handles (B, ..., N, M) @ (B, ..., M, P) -> (B, ..., N, P)
        # rgb is (B, H, W, 3). Treat as (B, H*W, 3).
        # M is (B, 3, 3).
        # rgb @ M.T -> (B, H*W, 3) @ (B, 3, 3).transpose(-1, -2)
        # -> (B, H*W, 3)
        
        b = rgb.shape[0]
        h, w = rgb.shape[1], rgb.shape[2]
        rgb_flat = rgb.view(b, -1, 3)
        M_t = M.transpose(-1, -2) # (B, 3, 3)
        out = torch.matmul(rgb_flat, M_t)
        out = out.view(b, h, w, 3)
        
    return _clip01(out)


def _tone_curve(rgb: torch.Tensor, curve: str, gamma: float) -> torch.Tensor:
    c = str(curve or "linear").lower()
    x = _clip01(rgb)
    if c in ("linear", "none"):
        return x
    if c in ("gamma",):
        g = float(max(gamma, 1e-6))
        return _clip01(torch.pow(x, 1.0 / g))
    if c in ("reinhard",):
        return _clip01(x / (1.0 + x))
    if c in ("filmic", "hable"):
        A = 0.15
        B = 0.50
        C = 0.10
        D = 0.20
        E = 0.02
        Fm = 0.30
        y = ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * Fm)) - E / Fm
        return _clip01(y)
    return x


def _gaussian_kernel_2d(sigma: float, device) -> torch.Tensor:
    if sigma <= 0:
        k = torch.tensor([[1.0]], dtype=torch.float64, device=device)
        return k / torch.sum(k)
    s = float(sigma)
    # Use a fixed radius for stability and to avoid Graph Breaks if compiled.
    # Radius of 15 is plenty for typical sharpening kernels.
    rad = 15
    x = torch.arange(-rad, rad + 1, dtype=torch.float64, device=device)
    xx, yy = torch.meshgrid(x, x, indexing="xy")
    k = torch.exp(-(xx * xx + yy * yy) / (2.0 * s * s))
    k = k / torch.clamp(torch.sum(k), min=1e-12)
    return k


def _unsharp_mask(rgb: torch.Tensor, sigma: float, amount: float) -> torch.Tensor:
    if sigma <= 0 or amount <= 0:
        return rgb
    # Assume sigma constant for batch
    k = _gaussian_kernel_2d(float(sigma), device=rgb.device).unsqueeze(0).unsqueeze(0)
    
    # Handle dims
    orig_ndim = rgb.ndim
    if orig_ndim == 3: # (H, W, 3)
        x = rgb.permute(2, 0, 1).unsqueeze(0) # (1, 3, H, W)
        b_size = 1
    else: # (B, H, W, 3)
        x = rgb.permute(0, 3, 1, 2) # (B, 3, H, W)
        b_size = x.shape[0]
        
    pad = k.shape[-1] // 2
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    
    # Groups = channels * batch? No, groups=channels usually, shared across batch.
    # Conv2d works on (N, C, H, W).
    # k is (1, 1, K, K). Expand to (C, 1, K, K) for groups=C.
    k3 = k.repeat(3, 1, 1, 1)
    
    blur = F.conv2d(x, k3, groups=3) # (B, 3, H, W)
    
    if orig_ndim == 3:
        blur = blur.squeeze(0).permute(1, 2, 0)
    else:
        blur = blur.permute(0, 2, 3, 1) # (B, H, W, 3)
        
    out = rgb + float(amount) * (rgb - blur)
    return _clip01(out)


def _to_uint8(rgb01: torch.Tensor) -> torch.Tensor:
    return (_clip01(rgb01) * 255.0 + 0.5).to(torch.uint8)


@dataclass(frozen=True)
class ISPConfig:
    enable: bool = True
    tone_curve: str = "gamma"
    gamma: float = 2.2
    sharpen_sigma_px: float = 0.0
    sharpen_amount: float = 0.0
    jpeg_roundtrip: bool = False
    jpeg_quality: int = 95


def linear_rgb_to_srgb_uint8(rgb01_linear: torch.Tensor, wb_rgb, apply_wb: bool, ccm, apply_ccm: bool, isp: ISPConfig | None = None) -> torch.Tensor:
    x = rgb01_linear.to(torch.float64)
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
            # JPEG roundtrip is hard to batch on GPU efficiently via PIL.
            # We must loop over batch on CPU.
            q = int(max(min(int(isp.jpeg_quality), 100), 10))
            
            # Move to CPU numpy
            out_cpu = out.cpu().numpy() # (B, H, W, 3) or (H, W, 3)
            if out_cpu.ndim == 3:
                out_cpu = out_cpu[None, ...]
                
            res_list = []
            for i in range(out_cpu.shape[0]):
                im = Image.fromarray(out_cpu[i], mode="RGB")
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=q, subsampling=2)
                buf.seek(0)
                res_list.append(np.array(Image.open(buf).convert("RGB"), dtype=np.uint8))
            
            out_np = np.stack(res_list, axis=0)
            if rgb01_linear.ndim == 3:
                out_np = out_np[0]
                
            out = torch.from_numpy(out_np).to(device=rgb01_linear.device)
            
    return out
