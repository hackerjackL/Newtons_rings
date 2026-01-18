
import torch
import torch.nn as nn
import numpy as np

class PhysicsLoss(nn.Module):
    """
    Physics-Informed Loss for Newton's Rings.
    Constraints the relationship between Ring Radii (r), Wavelength (lambda), and Curvature (R).
    
    Formula: r_k^2 = k * lambda * R / n
    
    Since our model predicts R directly from image, we need a way to check consistency.
    One way: 
    1. Predict R.
    2. Extract 'r' (ring radii) from image using differentiable operations? Difficult.
    3. Instead, synthesize a theoretical ring pattern from predicted R and compare with input image.
       (Reconstruction Loss / Inverse Rendering)
    
    Simplified Physics Loss:
    I_pred(x, y) = cos(4 * pi * n * (x^2+y^2)/(2*R_pred) / lambda)
    Loss = MSE(I_input, I_pred)
    """
    def __init__(self, device):
        super().__init__()
        self.device = device
        
    def forward(self, pred_R, images, wavelengths, refractive_index=None, pixel_size=5.0e-6):
        """
        pred_R: (B, 1)
        images: (B, 3, H, W) - We use Grayscale for physics match
        wavelengths: (B, 1)
        refractive_index: (B, 1) - Optional, defaults to 1.0 if None
        """
        B, C, H, W = images.shape
        
        # Grid
        y, x = torch.meshgrid(torch.arange(H, device=self.device), torch.arange(W, device=self.device), indexing='ij')
        cx, cy = W/2, H/2
        r2 = ((x - cx)**2 + (y - cy)**2) * (pixel_size**2) # r^2 in meters^2
        r2 = r2.unsqueeze(0).expand(B, -1, -1) # (B, H, W)
        
        # Phase = 2 * pi * 2 * n * t / lambda
        # t = r^2 / (2R)
        # Phase = 2 * pi * n * r^2 / (R * lambda)
        # Assume n=1 for air gap (or 1.5 for glass, dataset varies)
        # Let's use effective wavelength lambda_eff = lambda / n
        
        # We compute the theoretical phase pattern
        # pred_R: (B, 1)
        # r2: (B, H, W)
        # wavelengths: (B, 1)
        
        # Avoid division by zero
        R_safe = torch.clamp(pred_R.view(B, 1, 1), min=1e-3)
        wl_safe = torch.clamp(wavelengths.view(B, 1, 1), min=1e-9)
        
        if refractive_index is None:
            n_safe = 1.0
        else:
            n_safe = torch.clamp(refractive_index.view(B, 1, 1), min=1.0)
        
        # Theoretical Phase Map
        # Note: Factor of 2 because of reflection path difference (2t)
        # Phase = (2 * pi / lambda) * 2 * (r^2 / 2R) = 2 * pi * n * r^2 / (lambda * R)
        phase_map = 2.0 * np.pi * n_safe * r2 / (wl_safe * R_safe)
        
        # Generate synthetic interference pattern (Cos)
        # We don't know the exact phase offset or amplitude envelope, so we generate a normalized pattern
        synth_img = torch.cos(phase_map)
        
        # --- FFT Based Loss ---
        # Since pixel-wise MSE fails due to unknown phase offset, we compare the frequency content.
        # Ideally, the radial frequency distribution should match.
        
        # 1. Compute 2D FFT of real image (Green channel usually best signal)
        # images is (B, C, H, W). If C=3, take index 1. If C=1, take 0.
        if C == 3:
            real_mono = images[:, 1, :, :]
        else:
            real_mono = images[:, 0, :, :]
            
        fft_real = torch.fft.rfft2(real_mono, norm="ortho")
        mag_real = torch.abs(fft_real)
        
        # 2. Compute 2D FFT of synthetic image
        fft_synth = torch.fft.rfft2(synth_img, norm="ortho")
        mag_synth = torch.abs(fft_synth)
        
        # 3. Loss = MSE of Magnitude Spectra
        # We log-scale magnitudes to handle high dynamic range of FFT
        loss = torch.nn.functional.mse_loss(torch.log1p(mag_real), torch.log1p(mag_synth))
        
        return loss

# Legacy placeholder, now aliased to class logic if needed, or removed.
def fft_physics_loss(pred_R, images, wavelengths, refractive_index=None, pixel_size=5.0e-6):
    """
    Check if predicted R is consistent with image frequency content.
    """
    loss_fn = PhysicsLoss(pred_R.device)
    return loss_fn(pred_R, images, wavelengths, refractive_index, pixel_size)
