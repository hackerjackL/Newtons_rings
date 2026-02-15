import torch
import cv2
import numpy as np
import json
import joblib
from pathlib import Path
from torchvision import transforms
from PIL import Image
import sys
import os

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))
from baselines.common.dl_utils import create_model

def denormalize_xi(norm_xi, xi_min=2.0, xi_max=6.0):
    log_xi = norm_xi * (xi_max - xi_min) + xi_min
    return 10**log_xi

def main():
    aug_dir = Path("real_world_aug_test")
    model_path = "runs/final_matrix_20k/dl/vit_b_16_decoupled/best.pth"
    ground_truth_r = 1.4432
    wavelength = 589.3e-9
    n_index = 1.0
    pixel_size = 2.138e-6 

    if not aug_dir.exists():
        print(f"Error: {aug_dir} not found.")
        return

    print(f"🔬 Running Batch Inference on Augmented Real Images...")
    print(f"Model: Hybrid ViT-B-16 (20k)")
    
    # Load Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model("vit_b_16", pretrained=False, in_channels=3)
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device).eval()

    results = []
    
    # Process each augmented image
    for img_path in sorted(aug_dir.glob("*.jpg")):
        img_pil = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img_pil.size
        
        # Standardize preprocessing
        img_std = cv2.resize(np.array(img_pil), (448, 448), interpolation=cv2.INTER_AREA)
        eff_scale = 448.0 / orig_h
        d_eff = pixel_size / eff_scale
        
        img_tensor = transforms.ToTensor()(Image.fromarray(img_std)).unsqueeze(0).to(device)
        
        with torch.no_grad():
            out, _ = model(img_tensor)
            xi_pred = denormalize_xi(out.item())
        
        r_pred = xi_pred * n_index * (d_eff**2) / wavelength
        error = abs(r_pred - ground_truth_r) / ground_truth_r * 100
        
        results.append({
            "name": img_path.name,
            "r": r_pred,
            "error": error
        })
        print(f"  - {img_path.name:25}: R={r_pred:.4f}m, Error={error:.2f}%")

    # Statistics
    rs = [res['r'] for res in results]
    mean_r = np.mean(rs)
    std_r = np.std(rs)
    mean_err = np.mean([res['error'] for res in results])
    
    print("\n" + "="*60)
    print("      REAL WORLD ROBUSTNESS REPORT (N=10)")
    print("="*60)
    print(f"Target Radius R:    {ground_truth_r:.4f} m")
    print(f"Mean Prediction:    {mean_r:.4f} m")
    print(f"Standard Deviation: {std_r:.4f} m (Stability)")
    print(f"Mean MAPE:          {mean_err:.2f} %")
    print(f"Min/Max Range:      [{min(rs):.4f}, {max(rs):.4f}]")
    print("="*60)

if __name__ == "__main__":
    main()
