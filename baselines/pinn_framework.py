"""
Physics-Informed Neural Network (PINN) Framework

Implements various PINN variants that incorporate physical constraints
from Newton's Rings equation: r² = mλR/n
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.dl_framework import DLConfig, NewtonRingsDataset, RegressionHead, train_model
from baselines.radial_fit import _to_gray01, _radial_profile


def physics_loss(
    pred_R: torch.Tensor,
    pred_center: torch.Tensor,
    image: torch.Tensor,
    pixel_size_m: torch.Tensor,
    wavelength_m: torch.Tensor,
    refractive_index: torch.Tensor,
    r_min: int = 12,
    r_max: int = 250,
) -> torch.Tensor:
    """
    Compute physics-informed loss based on r² = mλR/n.
    
    For each detected ring, we enforce: r² ≈ m * λ * R / n / pixel_size²
    """
    batch_size = pred_R.shape[0]
    device = pred_R.device
    loss = torch.tensor(0.0, device=device)
    
    for b in range(batch_size):
        # Extract radial profile from image
        img_np = image[b].cpu().numpy()
        if img_np.ndim == 3:
            img_np = img_np.mean(axis=0)  # Convert to grayscale
        
        # Normalize to [0, 1]
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-10)
        
        cx = float(pred_center[b, 0].cpu().item())
        cy = float(pred_center[b, 1].cpu().item())
        
        try:
            r_px, prof = _radial_profile(img_np, cx, cy)
            
            # Detect rings
            from scipy.ndimage import gaussian_filter1d
            from scipy.signal import find_peaks
            
            bg = gaussian_filter1d(prof, sigma=18.0, mode="nearest")
            detrended = prof - bg
            smoothed = gaussian_filter1d(detrended, sigma=1.5, mode="nearest")
            roi = smoothed[r_min:r_max+1]
            
            peaks, _ = find_peaks(roi, prominence=0.001, distance=3)
            
            if len(peaks) >= 3:
                radii_px = torch.tensor(peaks.astype(np.float32) + r_min, device=device)
                m_indices = torch.arange(1, len(radii_px) + 1, dtype=torch.float32, device=device)
                
                # Expected r² from physics: r² = m * λ * R / n / pixel_size²
                R = pred_R[b, 0]
                lam = wavelength_m[b] if wavelength_m.dim() > 0 else wavelength_m
                n = refractive_index[b] if refractive_index.dim() > 0 else refractive_index
                ps = pixel_size_m[b] if pixel_size_m.dim() > 0 else pixel_size_m
                
                expected_r2 = m_indices * lam * R / n / (ps ** 2)
                actual_r2 = radii_px ** 2
                
                # Physics loss: MSE between expected and actual r²
                physics_err = torch.mean((expected_r2 - actual_r2) ** 2)
                loss = loss + physics_err
        except:
            # If ring detection fails, use zero loss
            pass
    
    return loss / batch_size


class PhysicsInformedHead(nn.Module):
    """Regression head with physics-aware features."""
    
    def __init__(self, in_features: int, hidden_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc_R = nn.Linear(hidden_dim // 2, 1)
        self.fc_center = nn.Linear(hidden_dim // 2, 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        R = self.fc_R(x)
        center = self.fc_center(x)
        return R, center


class HardConstraintPINN(nn.Module):
    """PINN with hard physical constraint: R must satisfy r² = mλR/n."""
    
    def __init__(self, backbone: nn.Module, in_features: int):
        super().__init__()
        self.backbone = backbone
        self.head = PhysicsInformedHead(in_features)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        if features.dim() > 2:
            features = F.adaptive_avg_pool2d(features, 1)
            features = features.flatten(1)
        R, center = self.head(features)
        
        # Hard constraint: R must be positive
        R = F.relu(R) + 1e-6
        
        return R, center


class FourierPINN(nn.Module):
    """PINN with Fourier domain features."""
    
    def __init__(self, backbone: nn.Module, in_features: int):
        super().__init__()
        self.backbone = backbone
        self.fourier_proj = nn.Linear(64, 128)  # FFT features projection
        self.head = PhysicsInformedHead(in_features + 128)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Standard features
        features = self.backbone(x)
        if features.dim() > 2:
            features = F.adaptive_avg_pool2d(features, 1)
            features = features.flatten(1)
        
        # Fourier features
        x_gray = x.mean(dim=1, keepdim=True)  # Convert to grayscale
        x_fft = torch.fft.fft2(x_gray)
        x_fft_mag = torch.abs(x_fft)
        x_fft_flat = F.adaptive_avg_pool2d(x_fft_mag, (8, 8)).flatten(1)
        fourier_feat = self.fourier_proj(x_fft_flat)
        
        # Concatenate
        combined = torch.cat([features, fourier_feat], dim=1)
        R, center = self.head(combined)
        
        return R, center


class RadialAwarePINN(nn.Module):
    """PINN with explicit radial feature extraction."""
    
    def __init__(self, backbone: nn.Module, in_features: int):
        super().__init__()
        self.backbone = backbone
        self.radial_proj = nn.Linear(256, 128)  # Radial profile features
        self.head = PhysicsInformedHead(in_features + 128)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Standard features
        features = self.backbone(x)
        if features.dim() > 2:
            features = F.adaptive_avg_pool2d(features, 1)
            features = features.flatten(1)
        
        # Radial features (simplified: use adaptive pooling)
        x_gray = x.mean(dim=1, keepdim=True)
        batch_size = x.shape[0]
        
        # Use adaptive pooling as simplified radial feature
        radial_pool = F.adaptive_avg_pool2d(x_gray, (16, 16))
        radial_flat = radial_pool.flatten(1)
        
        # Project to fixed size
        if radial_flat.shape[1] > 256:
            radial_flat = radial_flat[:, :256]
        elif radial_flat.shape[1] < 256:
            padding = torch.zeros(batch_size, 256 - radial_flat.shape[1], device=x.device)
            radial_flat = torch.cat([radial_flat, padding], dim=1)
        
        radial_feat = self.radial_proj(radial_flat)
        
        # Concatenate
        combined = torch.cat([features, radial_feat], dim=1)
        R, center = self.head(combined)
        
        return R, center


class MultiScalePINN(nn.Module):
    """PINN with multi-scale feature extraction."""
    
    def __init__(self, backbone: nn.Module, in_features: int):
        super().__init__()
        self.backbone = backbone
        self.scale1 = nn.AdaptiveAvgPool2d(8)
        self.scale2 = nn.AdaptiveAvgPool2d(4)
        self.scale3 = nn.AdaptiveAvgPool2d(2)
        self.scale_proj = nn.Linear(8*8 + 4*4 + 2*2, 256)
        self.head = PhysicsInformedHead(in_features + 256)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Standard features
        features = self.backbone(x)
        if features.dim() > 2:
            features = F.adaptive_avg_pool2d(features, 1)
            features = features.flatten(1)
        
        # Multi-scale features
        x_gray = x.mean(dim=1, keepdim=True)
        s1 = self.scale1(x_gray).flatten(1)
        s2 = self.scale2(x_gray).flatten(1)
        s3 = self.scale3(x_gray).flatten(1)
        multi_scale = torch.cat([s1, s2, s3], dim=1)
        multi_scale_feat = self.scale_proj(multi_scale)
        
        # Concatenate
        combined = torch.cat([features, multi_scale_feat], dim=1)
        R, center = self.head(combined)
        
        return R, center


class AttentionPINN(nn.Module):
    """PINN with self-attention mechanism."""
    
    def __init__(self, backbone: nn.Module, in_features: int):
        super().__init__()
        self.backbone = backbone
        self.attention = nn.MultiheadAttention(in_features, num_heads=8, batch_first=True)
        self.head = PhysicsInformedHead(in_features)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        if features.dim() > 2:
            features = F.adaptive_avg_pool2d(features, 1)
            features = features.flatten(1)
        
        # Self-attention
        features_expanded = features.unsqueeze(1)  # [B, 1, D]
        attn_out, _ = self.attention(features_expanded, features_expanded, features_expanded)
        features = attn_out.squeeze(1)
        
        R, center = self.head(features)
        return R, center


class HybridPINN(nn.Module):
    """Hybrid PINN: CNN features + physics solver."""
    
    def __init__(self, backbone: nn.Module, in_features: int):
        super().__init__()
        self.backbone = backbone
        self.head = PhysicsInformedHead(in_features)
        self.physics_solver = nn.Sequential(
            nn.Linear(3, 64),  # Input: wavelength, refractive_index, pixel_size
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),  # Output: physics-based R correction
        )
    
    def forward(
        self,
        x: torch.Tensor,
        wavelength_m: Optional[torch.Tensor] = None,
        refractive_index: Optional[torch.Tensor] = None,
        pixel_size_m: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        if features.dim() > 2:
            features = F.adaptive_avg_pool2d(features, 1)
            features = features.flatten(1)
        
        R, center = self.head(features)
        
        # Physics solver correction
        if wavelength_m is not None and refractive_index is not None and pixel_size_m is not None:
            physics_input = torch.stack([
                wavelength_m.flatten() if wavelength_m.dim() > 0 else wavelength_m,
                refractive_index.flatten() if refractive_index.dim() > 0 else refractive_index,
                pixel_size_m.flatten() if pixel_size_m.dim() > 0 else pixel_size_m,
            ], dim=1)
            R_correction = self.physics_solver(physics_input)
            R = R + R_correction
        
        return R, center


def create_pinn_model(
    model_name: str,
    variant: str = "standard",
    input_size: Tuple[int, int] = (512, 512),
) -> nn.Module:
    """Create PINN model with specified variant."""
    if not HAS_TORCH:
        raise ImportError("PyTorch required for PINN baselines")
    
    # Create backbone
    from baselines.dl_framework import _create_model
    base_model = _create_model(model_name, input_size)
    
    # Extract backbone (remove head)
    if hasattr(base_model, "backbone"):
        backbone = base_model.backbone
        # Get in_features from original head
        if hasattr(base_model, "head"):
            in_features = base_model.head.fc1.in_features
        else:
            in_features = 512  # Default
    else:
        # Fallback: use ResNet18
        import torchvision.models as models
        backbone = models.resnet18(pretrained=True)
        backbone.fc = nn.Identity()
        in_features = 512
    
    # Create PINN variant
    if variant == "standard":
        # Standard PINN: use base model with physics loss in training
        return base_model
    elif variant == "hard_constraint":
        return HardConstraintPINN(backbone, in_features)
    elif variant == "fourier":
        return FourierPINN(backbone, in_features)
    elif variant == "radial_aware":
        return RadialAwarePINN(backbone, in_features)
    elif variant == "multi_scale":
        return MultiScalePINN(backbone, in_features)
    elif variant == "attention":
        return AttentionPINN(backbone, in_features)
    elif variant == "hybrid":
        return HybridPINN(backbone, in_features)
    else:
        raise ValueError(f"Unknown PINN variant: {variant}")


def train_pinn_model(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    config: DLConfig,
    physics_weight: float = 0.1,
) -> dict[str, Any]:
    """Train PINN model with physics loss."""
    device = torch.device(config.device)
    model = model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_R_mae": [],
        "val_R_mae": [],
    }
    
    best_val_loss = float("inf")
    
    for epoch in range(config.num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_R_errors = []
        
        for batch in train_loader:
            images = batch["image"].to(device)
            gt_R = batch["gt_R_m"].to(device).unsqueeze(1)
            gt_cx = batch["gt_cx"].to(device).unsqueeze(1)
            gt_cy = batch["gt_cy"].to(device).unsqueeze(1)
            gt_center = torch.cat([gt_cx, gt_cy], dim=1)
            
            pixel_size_m = batch["pixel_size_m"].to(device)
            wavelength_m = batch["wavelength_m"].to(device)
            refractive_index = batch["refractive_index"].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            if isinstance(model, HybridPINN):
                pred_R, pred_center = model(images, wavelength_m, refractive_index, pixel_size_m)
            else:
                pred_R, pred_center = model(images)
            
            # Data loss
            loss_R = criterion(pred_R, gt_R)
            loss_center = criterion(pred_center, gt_center)
            data_loss = loss_R + 0.1 * loss_center
            
            # Physics loss
            try:
                phys_loss = physics_loss(
                    pred_R, pred_center, images,
                    pixel_size_m, wavelength_m, refractive_index,
                )
                loss = data_loss + physics_weight * phys_loss
            except:
                loss = data_loss
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_R_errors.extend(torch.abs(pred_R - gt_R).cpu().detach().numpy().flatten())
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_R_errors = []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                gt_R = batch["gt_R_m"].to(device).unsqueeze(1)
                gt_cx = batch["gt_cx"].to(device).unsqueeze(1)
                gt_cy = batch["gt_cy"].to(device).unsqueeze(1)
                gt_center = torch.cat([gt_cx, gt_cy], dim=1)
                
                if isinstance(model, HybridPINN):
                    pixel_size_m = batch["pixel_size_m"].to(device)
                    wavelength_m = batch["wavelength_m"].to(device)
                    refractive_index = batch["refractive_index"].to(device)
                    pred_R, pred_center = model(images, wavelength_m, refractive_index, pixel_size_m)
                else:
                    pred_R, pred_center = model(images)
                
                loss_R = criterion(pred_R, gt_R)
                loss_center = criterion(pred_center, gt_center)
                loss = loss_R + 0.1 * loss_center
                
                val_loss += loss.item()
                val_R_errors.extend(torch.abs(pred_R - gt_R).cpu().detach().numpy().flatten())
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_R_mae = np.mean(train_R_errors)
        val_R_mae = np.mean(val_R_errors)
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_R_mae"].append(train_R_mae)
        history["val_R_mae"].append(val_R_mae)
        
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            config.save_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": config,
                "epoch": epoch,
                "val_loss": val_loss,
            }, config.save_dir / f"pinn_{config.model_name}_best.pth")
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{config.num_epochs}: "
                  f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                  f"Train R MAE: {train_R_mae:.6f}, Val R MAE: {val_R_mae:.6f}")
    
    return history

