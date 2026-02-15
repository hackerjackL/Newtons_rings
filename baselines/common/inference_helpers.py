
import os
import cv2
import numpy as np
import torch
import joblib
import json
from PIL import Image
from torchvision import transforms

def detect_rings_center(img_gray):
    """
    Automatic center detection for Newton's rings.
    Uses a combination of blurring and Hough Circle Transform or Intensity centroid.
    """
    # 1. Preprocess for center detection
    blurred = cv2.GaussianBlur(img_gray, (9, 9), 2)
    
    # 2. Try Hough Circles (works well for clear rings)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
        param1=50, param2=30, minRadius=10, maxRadius=200
    )
    
    if circles is not None:
        # Take the most prominent circle's center
        circles = np.round(circles[0, :]).astype("int")
        return float(circles[0][0]), float(circles[0][1])
    
    # 3. Fallback: Intensity centroid (works for vignetted images)
    # Newton's rings center is often the darkest/brightest point
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(blurred)
    # Usually the center is the point of contact (dark spot in standard setup)
    return float(min_loc[0]), float(min_loc[1])

def preprocess_real_image(image_path, target_size=448, mode="rgb", pixel_size=10e-6):
    """
    Load, center-crop, and normalize a real-world image.
    pixel_size: Actual physical size of one pixel in meters.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Could not read image at {image_path}")
        
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 1. Detect center
    cx, cy = detect_rings_center(img_gray)
    
    # 2. Physical Standardization: 
    # We want to crop an area that matches the TRAINING physical scale.
    # Training images were 512x512 at 10um/pixel = 5.12mm total.
    target_physical_size = 5.12e-3 
    crop_half_px = int((target_physical_size / 2.0) / pixel_size)
    
    h, w = img_gray.shape
    x1 = max(0, int(cx - crop_half_px))
    y1 = max(0, int(cy - crop_half_px))
    x2 = min(w, int(cx + crop_half_px))
    y2 = min(h, int(cy + crop_half_px))
    
    img_cropped = img_bgr[y1:y2, x1:x2]
    
    if img_cropped.size == 0:
        # Emergency fallback
        crop_size = min(h, w, 1024)
        x1, y1 = (w - crop_size) // 2, (h - crop_size) // 2
        img_cropped = img_bgr[y1:y1+crop_size, x1:x1+crop_size]
    
    # 3. Resize and Transform
    h_crop, w_crop = img_cropped.shape[:2]
    # Calculate effective pixel size after resize
    # Physical size of crop = pixel_size * w_crop
    # Effective pixel size = (pixel_size * w_crop) / target_size
    eff_pixel_size = (pixel_size * w_crop) / float(target_size)

    if mode == "rgb":
        img_rgb = cv2.cvtColor(img_cropped, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        transform = transforms.Compose([
            transforms.Resize((target_size, target_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        return transform(pil_img).unsqueeze(0), eff_pixel_size
    else:
        # Grayscale or Raw handling
        img_resized = cv2.resize(img_gray, (target_size, target_size))
        img_tensor = torch.from_numpy(img_resized).float().unsqueeze(0).unsqueeze(0) / 255.0
        return img_tensor, eff_pixel_size

def load_dl_model_for_inference(model_path, model_name, use_physics=True, in_channels=3, device="cuda"):
    """
    Helper to load a DL model from checkpoint.
    """
    if "fno" in model_name:
        from baselines.common.fno_model import FNO2d
        model = FNO2d(modes1=16, modes2=16, width=64, in_channels=in_channels, physics_dim=3 if use_physics else 0)
    else:
        from baselines.common.dl_utils import create_model
        model = create_model(model_name, pretrained=False, in_channels=in_channels, use_physics=use_physics)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model

def load_ml_model_for_inference(model_dir):
    """
    Helper to load ML model, scaler, and config.
    Supports both combined joblib and separate files.
    """
    # 1. Try to find the combined joblib file
    files = os.listdir(model_dir)
    joblib_files = [f for f in files if f.endswith(".joblib") and "model" in f]
    config_files = [f for f in files if f.endswith(".json") and "results" in f]
    
    if joblib_files:
        model_path = os.path.join(model_dir, joblib_files[0])
        checkpoint = joblib.load(model_path)
        
        if isinstance(checkpoint, dict) and "model" in checkpoint and "scaler" in checkpoint:
            model = checkpoint["model"]
            scaler = checkpoint["scaler"]
        else:
            # Fallback for old separate format if needed, but here it seems we have the model directly
            model = checkpoint
            scaler_path = os.path.join(model_dir, "scaler.joblib")
            if os.path.exists(scaler_path):
                scaler = joblib.load(scaler_path)
            else:
                scaler = None # Or a dummy scaler
    else:
        raise FileNotFoundError(f"No ML model found in {model_dir}")

    # Load config from results.json
    config = {}
    if config_files:
        with open(os.path.join(model_dir, config_files[0]), "r") as f:
            results = json.load(f)
            config = {
                "feature": results.get("feature", "hog"),
                "use_physics": results.get("use_physics", True)
            }
    
    return model, scaler, config
