
import torch
import numpy as np
import os
import sys
from abc import ABC, abstractmethod

class BaseInferenceEngine(ABC):
    @abstractmethod
    def predict(self, image_path, wavelength, n_index, pixel_size=10e-6):
        pass

class DLInferenceEngine(BaseInferenceEngine):
    def __init__(self, model_path, model_name, mode="rgb", use_physics=True, target_range=None, device="cuda"):
        from baselines.common.inference_helpers import load_dl_model_for_inference
        self.device = device
        self.use_physics = use_physics
        self.target_range = target_range
        self.mode = mode
        
        in_channels = 3 if mode == "rgb" else 1
        self.model = load_dl_model_for_inference(model_path, model_name, use_physics, in_channels, device)

    def predict(self, image_path, wavelength, n_index, pixel_size=10e-6):
        from baselines.common.inference_helpers import preprocess_real_image
        
        # In Decoupled Architecture, AI only sees the image
        img_tensor, eff_pixel_size = preprocess_real_image(image_path, mode=self.mode, pixel_size=pixel_size)
        img_tensor = img_tensor.to(self.device)
        
        with torch.no_grad():
            # Model no longer takes physical parameters as input modulation
            pred_norm, _ = self.model(img_tensor)
        
        # 1. Denormalize to get the invariant xi
        norm_val = pred_norm.cpu().item()
        log_xi = norm_val * (6.0 - 2.0) + 2.0
        pred_xi = 10**log_xi
        
        # 2. Physics-Decoupled Reconstruction: R = xi * d^2 / lambda
        # We MUST use the eff_pixel_size because the CNN saw the image at that resolution
        pred_r = pred_xi * (eff_pixel_size**2) / (wavelength + 1e-12)
            
        return float(pred_r)

class MLInferenceEngine(BaseInferenceEngine):
    def __init__(self, model_dir):
        from baselines.common.inference_helpers import load_ml_model_for_inference
        self.model, self.scaler, self.config = load_ml_model_for_inference(model_dir)
        self.feature_name = self.config.get("feature", "hog")

    def predict(self, image_path, wavelength, n_index, pixel_size=10e-6):
        import cv2
        from baselines.common.ml_utils import preprocess_gray, feat_hog, feat_lbp, feat_polar_stats
        from baselines.common.inference_helpers import detect_rings_center
        
        img_bgr = cv2.imread(image_path)
        # Use physical scale standardization for ML too
        from baselines.methods.ml.run_ml import get_standardized_image
        img_std = get_standardized_image(img_bgr, pixel_size)
        
        img_gray = preprocess_gray(img_std)
        cx, cy = detect_rings_center(img_gray)
        
        # Extract features
        if self.feature_name == "hog":
            feat = feat_hog(img_gray)
        elif self.feature_name == "lbp":
            feat = feat_lbp(img_gray)
        elif self.feature_name == "polar":
            feat = feat_polar_stats(img_gray, cx, cy)
        else:
            raise ValueError(f"Feature {self.feature_name} not supported in inference.")
            
        # Add physics if needed (Normalized)
        if self.config.get("use_physics", False):
            wave_norm = (wavelength - 300e-9) / (500e-9)
            n_norm = (n_index - 1.0) / 0.8
            feat = np.append(feat, [wave_norm, n_norm])
            
        # Scale and Predict
        feat_scaled = self.scaler.transform(feat.reshape(1, -1))
        norm_val = self.model.predict(feat_scaled)[0]
        
        # 1. Denormalize to get the invariant xi (ML models now predict normalized xi)
        log_xi = norm_val * (6.0 - 2.0) + 2.0
        pred_xi = 10**log_xi
        
        # 2. Physics-Decoupled Reconstruction: R = xi * d^2 / lambda
        # Standardized image uses 10um/px scale (from run_ml.py)
        std_pixel_size = 10.0e-6 
        pred_r = pred_xi * (std_pixel_size**2) / (wavelength + 1e-12)
        
        return float(pred_r)

class ClassicalInferenceEngine(BaseInferenceEngine):
    def __init__(self, mode="rgb", method="ftp"):
        self.mode = mode
        self.method = method

    def predict(self, image_path, wavelength, n_index, pixel_size=10e-6):
        import cv2
        import numpy as np
        from baselines.common.inference_helpers import detect_rings_center
        
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
            
        if self.mode == "rgb":
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_to_process = img_rgb
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_to_process = gray
            
        # 1. Detect Center
        cx, cy = detect_rings_center(gray)
        
        if self.method == "ftp":
            return self._predict_ftp(img_to_process, wavelength, n_index, pixel_size, cx, cy)
        elif self.method == "hough":
            return self._predict_hough(img_to_process, wavelength, n_index, pixel_size, cx, cy)
        elif self.method == "wavelet":
            return self._predict_wavelet(img_to_process, wavelength, n_index, pixel_size, cx, cy)
        elif self.method == "fringe":
            return self._predict_fringe(img_to_process, wavelength, n_index, pixel_size, cx, cy)
        else:
            raise ValueError(f"Unknown classical method: {self.method}")

    def _predict_ftp(self, img, wavelength, n_index, pixel_size, cx, cy):
        from baselines.methods.classical.fourier_transform import fourier_analysis
        return fourier_analysis(img, wavelength, n_index, pixel_size, cx, cy)
        
    def _predict_hough(self, img, wavelength, n_index, pixel_size, cx, cy):
        from baselines.methods.classical.hough_transform import process_single_image
        return process_single_image((img, wavelength, n_index, pixel_size, cx, cy))
        
    def _predict_wavelet(self, img, wavelength, n_index, pixel_size, cx, cy):
        from baselines.methods.classical.wavelet_transform import extract_radial_profile, wavelet_analysis
        profile = extract_radial_profile(img, cx, cy)
        return wavelet_analysis(profile, wavelength, n_index, pixel_size)
        
    def _predict_fringe(self, img, wavelength, n_index, pixel_size, cx, cy):
        from baselines.methods.classical.phase_unwrapping import phase_unwrapping_analysis
        # Note: phase_unwrapping_analysis currently doesn't take cx, cy, it assumes center
        # We might need to crop it around cx, cy first or modify it.
        # For now let's just pass the image.
        return phase_unwrapping_analysis(img, wavelength, n_index, pixel_size)
