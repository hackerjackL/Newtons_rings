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
from tqdm import tqdm

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))
from baselines.common.dl_utils import create_model
from baselines.common.ml_utils import feat_polar_stats, feat_fft_stats, feat_sobel_stats
from baselines.methods.classical.fourier_transform import fourier_analysis
from baselines.methods.classical.hough_transform import process_single_image as hough_analysis

def denormalize_xi(norm_xi, xi_min=2.0, xi_max=6.0):
    log_xi = norm_xi * (xi_max - xi_min) + xi_min
    return 10**log_xi

def predict_dl(model, device, image_path, wavelength, n_index, pixel_size):
    # 2. Preprocess Image
    img_pil = Image.open(image_path).convert('RGB')
    orig_w, orig_h = img_pil.size
    # DL model trained on 448x448
    transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor()
    ])
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    effective_scale = 448.0 / orig_h

    # 3. Predict
    with torch.no_grad():
        out, _ = model(img_tensor)
        norm_xi = out.item()
    
    # 4. Convert to R
    xi_pred = denormalize_xi(norm_xi)
    d_eff = pixel_size / effective_scale
    r_pred = xi_pred * n_index * (d_eff**2) / wavelength
    return r_pred

def predict_ml(model, scaler, image_path, wavelength, n_index, pixel_size):
    # 2. Preprocess
    img_bgr = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img_rgb.shape[:2]
    
    # ML features extracted from 448x448
    img_std = cv2.resize(img_rgb, (448, 448), interpolation=cv2.INTER_AREA)
    effective_scale = 448.0 / orig_h
    
    gray = cv2.cvtColor(img_std, cv2.COLOR_RGB2GRAY)
    if gray.dtype != np.uint8:
        gray = (gray * 255).clip(0, 255).astype(np.uint8)
    
    # 3. Feature Extraction (COMBO: Polar + FFT + Sobel)
    cx, cy = 224.0, 224.0 # Assume center
    feat_polar = feat_polar_stats(gray, cx, cy)
    feat_fft = feat_fft_stats(gray)
    feat_sobel = feat_sobel_stats(gray)
    feat = np.hstack([feat_polar, feat_fft, feat_sobel])
    
    # 4. Append Physics
    w_norm = (wavelength - 300e-9) / (500e-9)
    n_norm = (n_index - 1.0) / 0.8
    feat = np.append(feat, [w_norm, n_norm])
    
    # 5. Predict
    feat_scaled = scaler.transform(feat.reshape(1, -1), physics_dim=2)
    norm_xi = model.predict(feat_scaled)[0]
    
    # 6. Convert to R
    xi_pred = denormalize_xi(norm_xi)
    d_eff = pixel_size / effective_scale
    r_pred = xi_pred * n_index * (d_eff**2) / wavelength
    return r_pred

def main():
    dir_path = Path("r1443.2")
    ground_truth_r = 1.4432
    wavelength = 589.3e-9
    n_index = 1.0
    
    print(f"🚀 Calibration Mode on: {dir_path}")
    print(f"Known Physics: R={ground_truth_r}m, λ={wavelength*1e9:.1f}nm")

    # 1. Prepare Models (Same as before)
    dl_model_path = "runs/final_matrix_20k/dl/vit_b_16_decoupled/best.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dl_model = create_model("vit_b_16", pretrained=False, in_channels=3)
    checkpoint = torch.load(dl_model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    dl_model.load_state_dict(state_dict)
    dl_model.to(device).eval()

    ml_checkpoint = joblib.load("runs/final_matrix_20k/ml/svr/model_combo_svr_rgb.joblib")
    ml_model, ml_scaler = ml_checkpoint["model"], ml_checkpoint["scaler"]

    # 2. Iterate Images
    img_files = sorted(list(dir_path.glob("*.bmp")))
    ips_dl, ips_ml, ips_ftp = [], [], []

    for img_p in tqdm(img_files, desc="Calibrating"):
        # Load and resize to 448 (our standard scale)
        img_bgr = cv2.imread(str(img_p))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_std = cv2.resize(img_rgb, (448, 448), interpolation=cv2.INTER_AREA)
        eff_scale = 448.0 / img_rgb.shape[0]
        
        # Get raw xi from models
        # DL
        img_tensor = transforms.ToTensor()(Image.fromarray(img_std)).unsqueeze(0).to(device)
        with torch.no_grad():
            out, _ = dl_model(img_tensor)
            xi_dl = denormalize_xi(out.item())
        
        # ML
        gray = cv2.cvtColor(img_std, cv2.COLOR_RGB2GRAY)
        feat = np.hstack([feat_polar_stats(gray, 224, 224), feat_fft_stats(gray), feat_sobel_stats(gray)])
        feat = np.append(feat, [(wavelength-300e-9)/500e-9, (n_index-1.0)/0.8])
        xi_ml = denormalize_xi(ml_model.predict(ml_scaler.transform(feat.reshape(1, -1), physics_dim=2))[0])
        
        # Classical FTP
        xi_ftp_raw = fourier_analysis(img_std, wavelength, n_index, 1.0, 224, 224) # Use 1.0 as dummy pixel size
        # From R = xi * n * d^2 / lambda => d = sqrt(R * lambda / (xi * n))
        # But our ftp_analysis returns R_est assuming pixel_size=1.0. 
        # So R_est = n / (f_rho * lambda). In our case, f_rho is in pixels^-2.
        # R_true = n / (f_rho_physical * lambda) = n / (f_rho_pixel * d^-2 * lambda) = R_est * d^2
        # So d = sqrt(R_true / R_est)
        
        # IPS (Implied Pixel Size) calculation: d = sqrt(R_true * lambda / (xi * n))
        # Since we resized to 448, the 'd' we get is the effective pixel size of the 448px image.
        # Real Pixel Size = d_448 * (448 / original_height)
        
        d_448_dl = np.sqrt(ground_truth_r * wavelength / (xi_dl * n_index))
        d_448_ml = np.sqrt(ground_truth_r * wavelength / (xi_ml * n_index))
        d_448_ftp = np.sqrt(ground_truth_r / xi_ftp_raw) if np.isfinite(xi_ftp_raw) else np.nan
        
        ips_dl.append(d_448_dl / eff_scale)
        ips_ml.append(d_448_ml / eff_scale)
        ips_ftp.append(d_448_ftp / eff_scale)

    # 3. Report
    def print_ips_stats(name, data):
        data = np.array([d for d in data if np.isfinite(d)])
        if len(data) == 0:
            print(f"[{name}] No valid data.")
            return
        print(f"[{name}] Implied Pixel Size:")
        print(f"  Mean: {np.mean(data)*1e6:.3f} um")
        print(f"  Std:  {np.std(data)*1e6:.3f} um (Stability)")
        print(f"  CV:   {np.std(data)/np.mean(data)*100:.2f}% (Consistency)")

    print("\n" + "="*50)
    print("      SYSTEM CALIBRATION REPORT (R=1.4432m)")
    print("="*50)
    print_ips_stats("DL - ViT-B-16", ips_dl)
    print("-" * 50)
    print_ips_stats("ML - SVR-Combo", ips_ml)
    print("-" * 50)
    print_ips_stats("Classical - FTP", ips_ftp)
    print("="*50)
    print("\n💡 结论：CV (变异系数) 越小，说明该模型提取物理特征的稳定性越高。")
    print("   Mean 值即为你这套成像系统的『真实物理像素尺寸』推估值。")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
