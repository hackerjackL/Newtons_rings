
import torch
import numpy as np
import sys
from pathlib import Path
import matplotlib.pyplot as plt

# Add src to path
ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT / "src"))

from newton_rings.core.simulator_base import ImageSpec
from newton_rings_torch.core.simulator_torch import NewtonRingsSimulatorTorch
# Import NumPy simulator logic directly to ensure we use the exact same logic
# We'll mock the numpy render call by using the functions we inspected or importing if available
# Since we don't have a clean "NewtonRingsSimulatorNumPy" class exposed easily without digging,
# we will rely on the fact that we can replicate the numpy logic locally or import low-level functions.

from newton_rings.imaging_utils import make_grid as make_grid_np
from newton_rings.core.spectral import broadband_interference_intensity as broadband_interference_intensity_np

def test_alignment():
    print("=== Alignment Test: NumPy vs Torch (Pure Physics) ===")
    
    # Parameters
    h, w = 256, 256
    pixel_size_m = 5.0e-6
    R = 0.5  # m
    lam = 600.0e-9 # m
    n = 1.0
    t0 = 0.0
    phi0 = 0.0
    
    # 1. NumPy Implementation
    center_xy = ((w-1)/2.0, (h-1)/2.0)
    xx, yy, dx, dy, r = make_grid_np(h, w, pixel_size_m, center_xy)
    
    t = t0 + (dx**2 + dy**2) / (2.0 * R)
    phase_coeff = 4.0 * np.pi * n * t
    
    # Monochromatic
    I_np, _ = broadband_interference_intensity_np(
        phase_coeff=phase_coeff,
        wavelengths_m=np.array([lam]),
        weights=np.array([1.0]),
        phi0=phi0,
        visibility=1.0,
        base=0.0,
        contrast=1.0,
        use_coherence_decay=False
    )
    
    # 2. Torch Implementation
    sim_torch = NewtonRingsSimulatorTorch(
        ImageSpec(height=h, width=w, pixel_size_m=pixel_size_m),
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype=torch.float64
    )
    
    params = {
        "curvature_radius_m": R,
        "wavelength_m": lam,
        "refractive_index": n,
        "t0_m": t0,
        "phase_offset_rad": phi0,
        "intensity_base": 0.0,
        "intensity_contrast": 1.0,
        "visibility": 1.0,
        "light_mode": "monochrome",
        "camera_mode": "gray",
        "camera_sensor": "none",
        "isp_cfg": {"enable": False}
    }
    
    # We use internal render methods to skip noise/blur for now, or just pass 0 sigma
    # But let's use the public API render() with clean params
    # Note: render() adds noise by default if not disabled.
    # We need to ensure noise is off.
    params.update({
        "read_noise_e": 0.0,
        "photons_per_pixel": 1e9, # High enough to ignore shot noise? No, shot noise is sqrt(N). 
        # To disable shot noise, we need a way to bypass it.
        # Looking at simulator_torch.py: apply_camera_noise is called.
        # We can't easily disable it via params unless we set camera_sensor="none" (done)
        # AND photons_per_pixel_rgb -> infinite?
        # Actually, let's use `render(..., layer='ideal01')` if available, or just check `return_maps=True`
    })
    
    # Generate Torch
    # We'll use the return_maps feature to get the ideal image before noise
    rng = torch.Generator(device=sim_torch.device).manual_seed(42)
    _, maps = sim_torch.render(params, rng, layer="L2", return_maps=True)
    I_torch = maps["ideal01"].cpu().numpy()
    
    # I_torch might be (H, W) or (H, W, 1)
    if I_torch.ndim == 3: I_torch = I_torch.squeeze()
    
    # Compare
    diff = np.abs(I_np - I_torch)
    mae = np.mean(diff)
    max_diff = np.max(diff)
    
    print(f"Mean Absolute Error: {mae:.2e}")
    print(f"Max Absolute Error:  {max_diff:.2e}")
    
    if max_diff > 1e-4:
        print("FAILED: Significant difference detected.")
    else:
        print("PASSED: Physics core is aligned.")

    # 3. Check Coordinate Grid
    # Torch internal grid
    # We can peek into sim_torch.render logic or just trust the result if it passes.
    
if __name__ == "__main__":
    test_alignment()
