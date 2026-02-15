
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from scipy.ndimage import gaussian_filter

def preprocess_gray(img_input):
    if isinstance(img_input, np.ndarray):
        img_np = img_input
    else:
        img_np = np.array(img_input)
        
    # Robust Max Projection / Bayer Handling
    if img_np.ndim == 3:
        if img_np.shape[2] == 3:
            gray = np.max(img_np, axis=2)
        else:
            # Bayer packed or other
            gray = img_np.mean(axis=2)
    elif img_np.ndim == 2:
        # Single channel
        # We assume the image is already demosaiced or intensity-based.
        # Aggressive downsampling (2x2 mean) for Bayer is risky if data is not actually Bayer.
        # So we just treat it as a high-bit-depth grayscale image.
        gray = img_np
    else:
        gray = img_np
        
    # Ensure uint8 for CLAHE and other OpenCV functions
    if gray.dtype != np.uint8:
        # Normalize to 0-255 using percentile clipping for better contrast
        p2, p98 = np.percentile(gray, (2, 98))
        gray_clipped = np.clip(gray, p2, p98)
        gray = cv2.normalize(gray_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    return gray

def polar_unwarp(img, center_x, center_y, max_radius=None):
    """
    Transform image to polar coordinates (r, theta).
    This turns concentric circles into vertical/horizontal lines.
    """
    h, w = img.shape[:2]
    if max_radius is None:
        max_radius = min(h, w) // 2
        
    # rows: radius, cols: angle
    # We use 360 or 720 angles
    polar_img = cv2.warpPolar(img, (max_radius, 360), (center_x, center_y), max_radius, cv2.WARP_POLAR_LINEAR)
    return polar_img

def feat_polar_stats(img, center_x, center_y):
    """
    Extract features from polar unwrapped image.
    Highly effective for concentric fringe patterns.
    """
    # Safety: ensure no NaN/Inf in input
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    
    # 1. Polar Transform
    polar = polar_unwarp(img, center_x, center_y)
    
    # Safety: warpPolar can sometimes produce artifacts
    polar = np.nan_to_num(polar, nan=0.0, posinf=1.0, neginf=0.0)
    
    # 2. Mean across angles (Radial Profile)
    # polar shape is (360, max_radius), so axis=0 averages over angles
    radial_profile = np.mean(polar, axis=0)
    
    # 3. Frequency Analysis on 1D Profile (FFT of the profile)
    n = len(radial_profile)
    if n < 2:
        return np.zeros(68) # 4 stats + 64 mag
        
    f = np.fft.rfft(radial_profile - np.mean(radial_profile))
    mag = np.abs(f)
    
    # Resample to fixed size
    if len(mag) > 0:
        mag_resampled = cv2.resize(mag.reshape(1, -1), (64, 1), interpolation=cv2.INTER_LINEAR).flatten()
    else:
        mag_resampled = np.zeros(64)
    
    # 4. Statistical features of the profile
    # Use nan-safe versions just in case
    stats = np.array([
        np.nanmean(radial_profile), 
        np.nanstd(radial_profile), 
        np.nanmax(radial_profile),
        np.argmax(radial_profile) / n if n > 0 else 0.0
    ])
    
    # Final safety check
    feat = np.hstack([stats, mag_resampled])
    return np.nan_to_num(feat, nan=0.0, posinf=1.0, neginf=0.0)

def feat_hog(gray):
    """Histogram of Oriented Gradients"""
    gray_small = cv2.resize(gray, (128, 128))
    fd = hog(gray_small, orientations=9, pixels_per_cell=(16, 16),
             cells_per_block=(2, 2), visualize=False)
    return fd

def feat_lbp(gray):
    """Local Binary Patterns (Texture)"""
    gray_small = cv2.resize(gray, (128, 128))
    radius = 3
    n_points = 8 * radius
    lbp = local_binary_pattern(gray_small, n_points, radius, method='uniform')
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist

def feat_glcm(gray):
    """Gray Level Co-occurrence Matrix (Texture)"""
    # Resize to speed up
    gray_small = cv2.resize(gray, (64, 64))
    # GLCM expects uint8
    glcm = graycomatrix(gray_small, distances=[1, 3], angles=[0, np.pi/4, np.pi/2], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast').ravel()
    dissimilarity = graycoprops(glcm, 'dissimilarity').ravel()
    homogeneity = graycoprops(glcm, 'homogeneity').ravel()
    energy = graycoprops(glcm, 'energy').ravel()
    correlation = graycoprops(glcm, 'correlation').ravel()
    return np.hstack([contrast, dissimilarity, homogeneity, energy, correlation])

def feat_gabor(gray):
    """Gabor Filter Bank (Texture/Frequency)"""
    gray_small = cv2.resize(gray, (64, 64))
    feats = []
    # 4 orientations, 2 scales
    for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
        for sigma in [1, 3]:
            kernel = cv2.getGaborKernel((15,15), sigma, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
            fimg = cv2.filter2D(gray_small, cv2.CV_8UC3, kernel)
            feats.append(fimg.mean())
            feats.append(fimg.std())
    return np.array(feats)

def feat_sobel_stats(gray):
    """Edge Statistics"""
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    mag = np.sqrt(sobelx**2 + sobely**2)
    
    # Histogram of gradient magnitudes
    hist, _ = np.histogram(mag, bins=32, range=(0, np.max(mag)), density=True)
    return np.hstack([mag.mean(), mag.std(), hist])

def feat_fft_stats(gray):
    """Global FFT Statistics"""
    gray_small = cv2.resize(gray, (128, 128))
    f = np.fft.fft2(gray_small)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20*np.log(np.abs(fshift)+1)
    
    # Radial average of power spectrum
    h, w = magnitude_spectrum.shape
    cy, cx = h//2, w//2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x-cx)**2 + (y-cy)**2).astype(int)
    tbin = np.bincount(r.ravel(), magnitude_spectrum.ravel())
    nr = np.bincount(r.ravel())
    radial_profile = tbin / np.maximum(nr, 1)
    
    # Resample to fixed size
    return radial_profile[:64] # First 64 frequency bins

from sklearn.preprocessing import StandardScaler
import numpy as np

class SeparateScaler:
    """
    Academic Grade Scaler:
    Separately scales image features and physics features to ensure 
    physics signals are not drowned out by high-dimensional image features.
    """
    def __init__(self):
        self.img_scaler = StandardScaler()
        self.phy_scaler = StandardScaler()
        self.has_physics = False

    def fit(self, X, physics_dim=2):
        if physics_dim > 0 and X.shape[1] > physics_dim:
            # Assume physics features are the last N columns
            self.img_scaler.fit(X[:, :-physics_dim])
            
            # Check if physics features are constant
            phy_data = X[:, -physics_dim:]
            if np.all(np.std(phy_data, axis=0) < 1e-9):
                # Constant physics features (like in ideal dataset)
                # Don't scale them, just keep as is
                self.has_physics = False
                self.img_scaler.fit(X) # Re-fit on everything or just keep image scaler
            else:
                self.phy_scaler.fit(phy_data)
                self.has_physics = True
        else:
            self.img_scaler.fit(X)
            self.has_physics = False
        return self

    def transform(self, X, physics_dim=2):
        if self.has_physics and physics_dim > 0:
            x_img = self.img_scaler.transform(X[:, :-physics_dim])
            x_phy = self.phy_scaler.transform(X[:, -physics_dim:])
            return np.hstack([x_img, x_phy])
        else:
            return self.img_scaler.transform(X)

from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge

def get_regressor(model_name):
    if model_name == "svr":
        return SVR(kernel='rbf', C=100, gamma='scale')
    elif model_name == "rf":
        return RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
    elif model_name == "knn":
        return KNeighborsRegressor(n_neighbors=5, n_jobs=-1)
    elif model_name == "xgb":
        return XGBRegressor(n_estimators=100, learning_rate=0.1, n_jobs=-1, random_state=42)
    elif model_name == "ridge":
        return Ridge(alpha=1.0)
    else:
        raise ValueError(f"Unknown ML model: {model_name}")
