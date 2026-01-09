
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
        # Single channel (could be Bayer)
        if img_np.dtype == np.uint16 or img_np.dtype == np.int32:
            # Scale to 8-bit for standard ML features
            # But let's check if it's Bayer
            h, w = img_np.shape
            if h % 2 == 0 and w % 2 == 0:
                # 2x2 mean pooling to remove Bayer pattern
                img_reshaped = img_np[:h-h%2, :w-w%2].reshape(h//2, 2, w//2, 2)
                gray = img_reshaped.mean(axis=(1, 3))
                # Resize back or keep small? Keep original size for feature extractors
                gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                gray = img_np
        else:
            gray = img_np
    else:
        gray = img_np
        
    # Ensure uint8 for CLAHE and other OpenCV functions
    if gray.dtype != np.uint8:
        # Normalize to 0-255
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    return gray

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
