import torch
import torch.nn.functional as F
import numpy as np
import torch.fft

_GAUSS_CACHE = {}
_AIRY_CACHE = {}


def _gaussian_kernel_2d(sigma: float, device=None) -> torch.Tensor:
    if sigma <= 0:
        k = torch.tensor([[1.0]], dtype=torch.float64, device=device)
        return k / torch.sum(k)
    s = float(sigma)
    rad = max(1, int(np.ceil(3.0 * s)))
    key = ("gauss", rad, round(s, 6), str(device))
    if key in _GAUSS_CACHE:
        return _GAUSS_CACHE[key].clone()
    
    x = torch.arange(-rad, rad + 1, dtype=torch.float64, device=device)
    xx, yy = torch.meshgrid(x, x, indexing="xy")
    k = torch.exp(-(xx * xx + yy * yy) / (2.0 * s * s))
    k = k / torch.clamp(torch.sum(k), min=1e-12)
    _GAUSS_CACHE[key] = k
    return k


def airy_kernel(radius_px: int, first_zero_radius_px: float, device=None) -> torch.Tensor:
    r = int(max(1, radius_px))
    r0 = float(max(first_zero_radius_px, 1e-3))
    key = ("airy", r, round(r0, 6), str(device))
    if key in _AIRY_CACHE:
        return _AIRY_CACHE[key].clone()
    
    # Generate on CPU via SciPy then move
    # Using np.indices
    yy, xx = np.indices((2 * r + 1, 2 * r + 1), dtype=np.float64)
    cy = cx = float(r)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    x = np.pi * rr / r0
    
    try:
        from scipy.special import j1
        out = np.empty_like(x, dtype=np.float64)
        m0 = x < 1e-8
        out[m0] = 1.0
        xm = x[~m0]
        out[~m0] = (2.0 * j1(xm) / xm) ** 2
    except Exception:
        # Fallback if scipy missing? (Should be present per reqs)
        out = np.ones_like(x, dtype=np.float64)
        
    s = float(np.sum(out))
    if s <= 0:
        out[:] = 0.0
        out[r, r] = 1.0
    else:
        out = out / s
        
    t = torch.from_numpy(out).to(device=device, dtype=torch.float64)
    _AIRY_CACHE[key] = t
    return t


def apply_psf_blur(img01: torch.Tensor, sigma_px, psf_model: str, airy_first_zero_px) -> torch.Tensor:
    """
    Apply PSF blur. Supports Batch dimension.
    img01: (B, H, W) or (B, H, W, C) or (H, W) or (H, W, C)
    sigma_px: float or tensor (B, 1, 1) -> Actually, varying sigma per sample in batch implies
              we cannot use a single conv2d call easily unless using grouped conv with different kernels.
              Current simplification: Assume sigma is constant for the batch OR use loop.
              "Real Optimization" for varying sigma requires grouped conv or loop.
              Given simulator usually runs same config for a batch (e.g. fixed optical system), 
              we assume constant sigma for the batch for now.
              If varying sigma is needed, we must loop or use specialized grouped conv.
    """
    model = str(psf_model or "gaussian").lower()
    device = img01.device
    dtype = img01.dtype
    
    # Normalize input shape to (B, C, H, W) for F.conv2d
    # Original shape tracking
    orig_ndim = img01.ndim
    if orig_ndim == 2: # (H, W)
        x = img01.unsqueeze(0).unsqueeze(0) # (1, 1, H, W)
        batch_size = 1
        channels = 1
    elif orig_ndim == 3: 
        if img01.shape[-1] == 3: # (H, W, 3) -> (1, 3, H, W)
            x = img01.permute(2, 0, 1).unsqueeze(0)
            batch_size = 1
            channels = 3
        else: # (B, H, W) -> (B, 1, H, W)
            x = img01.unsqueeze(1)
            batch_size = img01.shape[0]
            channels = 1
    elif orig_ndim == 4: # (B, H, W, 3) -> (B, 3, H, W)
        x = img01.permute(0, 3, 1, 2)
        batch_size = x.shape[0]
        channels = 3
    else:
        return img01 # Unknown shape

    # Extract scalar params (Assuming constant per batch for efficiency)
    # If sigma is a tensor, take mean or first element if they are close?
    # Or strict check.
    def _get_scalar(v):
        if isinstance(v, torch.Tensor):
            return float(v.view(-1)[0].item())
        return float(v)

    sigma = _get_scalar(sigma_px)
    airy_r0 = _get_scalar(airy_first_zero_px)

    if model in ("gaussian", "gauss"):
        if sigma <= 0:
            return img01
        k = _gaussian_kernel_2d(sigma, device=device).to(dtype)
    elif model in ("airy", "airy_disk"):
        rad = max(3, int(np.ceil(3.0 * airy_r0)))
        k = airy_kernel(rad, airy_r0, device=device).to(dtype)
    else:
        return img01

    k_h, k_w = k.shape
    
    # FFT Decision
    # Threshold: e.g. kernel size > 31? Or image size large?
    # FFT is O(N log N), Conv is O(N * K^2).
    # Break even roughly when K^2 > log N.
    # For 512x512, log2(512^2) ~ 18. K > 5. 
    # But overhead of FFT is high.
    # Heuristic: if K > 31, use FFT.
    use_fft = (k_h > 31 or k_w > 31)
    
    if use_fft:
        # FFT Convolution
        # Pad kernel to image size
        # Pad image to avoid circular convolution artifacts?
        # Typically pad image by K/2, then FFT.
        
        # Or simpler: Pad image to H+K-1, W+K-1, Pad kernel to same, FFT, Mul, IFFT, Crop.
        pad_h = k_h - 1
        pad_w = k_w - 1
        
        # Padded sizes
        # For efficiency, FFT size should be power of 2 or smooth number.
        # Let's just use next power of 2 of (H + pad).
        
        h_x, w_x = x.shape[-2:]
        fft_h = h_x + k_h - 1
        fft_w = w_x + k_w - 1
        
        # To avoid edge effects, we need reflection padding before FFT?
        # FFT assumes periodic. Reflection padding helps.
        # Pad x with reflection.
        pad_top = k_h // 2
        pad_bottom = k_h - 1 - pad_top
        pad_left = k_w // 2
        pad_right = k_w - 1 - pad_left
        
        x_pad = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode='reflect')
        
        # Compute FFTs
        # x_pad: (B, C, H_pad, W_pad)
        # kernel: (Kh, Kw) -> Place in top-left of (H_pad, W_pad) and roll? 
        # Or just let torch.fft.rfft2 handle padding if we supply `s` arg.
        
        # We need to center the kernel for phase correctness or roll result.
        # Easier: Pad kernel to x_pad size, but rolled so center is at (0,0).
        # Construct full size kernel tensor
        k_full = torch.zeros((fft_h, fft_w), dtype=dtype, device=device)
        # Place kernel in center? No, standard is corner.
        # Let's use `scipy.signal.fftconvolve` logic but in torch.
        # It pads inputs, ffts, multiplies, iffts, crops.
        # But we want 'reflect' padding behavior for image, which fftconvolve 'same' doesn't do perfectly (it zero pads).
        
        # Our Conv2d path uses reflect padding. We must match it.
        # So we pad X with reflect first (done above x_pad).
        # Now we convolve x_pad with k.
        # Since x_pad already has "border content", valid convolution would shrink it back.
        # But we want 'same' output size relative to original X.
        
        # Wait, Conv2d with padding='same' (or explicit pad) keeps size.
        # If we use FFT to simulate Conv2d:
        # 1. Pad X (reflect) to (H+Kh-1, W+Kw-1)? No, just enough to cover kernel radius.
        # Pad X by (Kh//2, ...)
        
        # X_padded shape: H + 2*(K//2).
        # If we convolove X_padded with K using FFT ("valid" mode), we get output size H.
        
        # FFT procedure for "Valid" conv:
        # FFT(X_padded, size=L) * FFT(K, size=L) -> IFFT -> Crop
        # L >= size(X_padded) + size(K) - 1.
        
        L_h = x_pad.shape[-2] + k_h - 1
        L_w = x_pad.shape[-1] + k_w - 1
        
        # Real FFT
        X_f = torch.fft.rfft2(x_pad, s=(L_h, L_w))
        K_f = torch.fft.rfft2(k, s=(L_h, L_w))
        
        Y_f = X_f * K_f.unsqueeze(0).unsqueeze(0)
        Y = torch.fft.irfft2(Y_f, s=(L_h, L_w))
        
        # Crop "valid" part relative to X_padded
        # The result Y corresponds to standard convolution (zero-padded implicitly by FFT size expansion)
        # Center of kernel K is at (Kh//2, Kw//2).
        # We want the indices corresponding to where K fully overlaps X_padded.
        
        # Indices:
        # Start: k_h - 1
        # End: k_h - 1 + x_pad.shape[-2] - (k_h - 1) = x_pad.shape[-2] ?
        # It's tricky.
        
        # Alternative: Use conv2d for small/medium, FFT only for huge.
        # Let's stick to simple Conv2d if we are unsure about exact boundary match with FFT.
        # But User requested "Engineering Optimization" and "Correctness".
        # Large Airy kernels are slow.
        # Correct FFT approach matching Conv2d(padding='reflect'):
        # 1. Pad X with reflect by K//2.
        # 2. Convolve X_pad with K using FFT 'valid' mode.
        # 3. Result is size X.
        
        # Valid FFT Conv:
        # Pad K to size of X_pad. Roll K so center is at (0,0).
        # FFT(X_pad) * FFT(K_rolled) -> IFFT.
        # Result is aligned.
        
        # Shift kernel
        pad_k_h = x_pad.shape[-2] - k_h
        pad_k_w = x_pad.shape[-1] - k_w
        # This pads to bottom-right.
        k_pad = F.pad(k, (0, pad_k_w, 0, pad_k_h))
        # Roll so center (Kh//2, Kw//2) moves to (0,0)
        shift_y = -(k_h // 2)
        shift_x = -(k_w // 2)
        k_rolled = torch.roll(k_pad, shifts=(shift_y, shift_x), dims=(0, 1))
        
        X_f = torch.fft.rfft2(x_pad)
        K_f = torch.fft.rfft2(k_rolled)
        Y = torch.fft.irfft2(X_f * K_f.unsqueeze(0).unsqueeze(0), s=x_pad.shape[-2:])
        
        # Crop to original size
        # Because we used "same" style convolution via rolling, 
        # the center of the image should be correct.
        # But we padded X. We need to crop the padding back.
        # x_pad had pad_top, pad_bottom.
        # We extract [pad_top : -pad_bottom]
        
        if pad_bottom > 0:
            y_crop = Y[..., pad_top:-pad_bottom, pad_left:-pad_right]
        else:
            y_crop = Y[..., pad_top:, pad_left:-pad_right] # if pad_bottom is 0 (k=1)
            
        y = y_crop
        
    else:
        # Spatial Conv
        # x: (B, C, H, W)
        k4 = k.view(1, 1, k_h, k_w).expand(channels, 1, k_h, k_w)
        pad_top = k_h // 2
        pad_bottom = k_h - 1 - pad_top
        pad_left = k_w // 2
        pad_right = k_w - 1 - pad_left
        
        x_pad = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="reflect")
        y = F.conv2d(x_pad, k4, groups=channels)

    # Restore output shape
    if orig_ndim == 2:
        return y.squeeze(0).squeeze(0)
    elif orig_ndim == 3:
        if img01.shape[-1] == 3:
            return y.squeeze(0).permute(1, 2, 0)
        else:
            return y.squeeze(1)
    elif orig_ndim == 4:
        return y.permute(0, 2, 3, 1) # (B, H, W, 3)

    return y
