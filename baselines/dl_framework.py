"""
Deep Learning Baseline Framework

Provides unified framework for training and inference of deep learning baselines.
All models follow the BaselineMethod protocol: only image + public constants as input.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as transforms
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.base import BaselineMethod, Prediction
from baselines.radial_fit import _to_gray01


@dataclass
class DLConfig:
    """Configuration for deep learning baseline."""
    model_name: str
    input_size: Tuple[int, int] = (512, 512)
    batch_size: int = 16
    learning_rate: float = 1e-4
    num_epochs: int = 50
    weight_decay: float = 1e-5
    device: str = "cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu"
    save_dir: Path = Path("runs/dl_models")
    seed: int = 42


class NewtonRingsDataset(Dataset):
    """Dataset for Newton Rings images.
    
    Supports:
    - Single labels file: labels_path = Path("labels/train.jsonl")
    - Multiple labels files (multi-domain): labels_path = [Path("labels/iid_train.jsonl"), Path("labels/wavelength_shift_train.jsonl")]
    - v4.0 domain structure: automatically loads {domain}_train.jsonl files
    """
    
    def __init__(
        self,
        labels_path: Path | List[Path],
        dataset_dir: Path,
        track: str = "srgb",
        transform: Optional[Any] = None,
        max_samples: Optional[int] = None,
        domains: Optional[List[str]] = None,
    ):
        """
        Args:
            labels_path: Single labels file path, or list of paths, or None (if using domains)
            dataset_dir: Dataset directory
            track: Image track (srgb, raw, etc.)
            transform: Image transform
            max_samples: Maximum number of samples to load
            domains: List of domain names (e.g., ["iid", "wavelength_shift"]). 
                     If provided, will load {domain}_train.jsonl files from labels_dir.
                     Overrides labels_path if both are provided.
        """
        self.dataset_dir = dataset_dir
        self.track = track
        self.transform = transform
        
        # Load labels
        self.samples = []
        
        # Option 1: Use domains parameter (v4.0 domain structure)
        if domains is not None:
            labels_dir = dataset_dir / "labels"
            labels_paths = []
            
            # Determine split type
            split_name = "train"  # Default
            if isinstance(labels_path, Path):
                # Extract split from filename (e.g., "train.jsonl" -> "train", "iid_train.jsonl" -> "train")
                parts = labels_path.stem.split("_")
                if len(parts) >= 2:
                    split_name = parts[-1]  # Last part is split name
                else:
                    split_name = labels_path.stem
            
            for domain in domains:
                domain_file = labels_dir / f"{domain}_{split_name}.jsonl"
                if domain_file.exists():
                    labels_paths.append(domain_file)
                else:
                    print(f"[WARN] Domain labels not found: {domain_file}")
            
            if labels_paths:
                labels_path = labels_paths
            else:
                raise FileNotFoundError(f"No domain labels found for domains: {domains} (split: {split_name})")
        
        # Option 2: Single or multiple labels files
        if isinstance(labels_path, Path):
            labels_paths = [labels_path]
        elif isinstance(labels_path, list):
            labels_paths = labels_path
        else:
            raise ValueError(f"Invalid labels_path type: {type(labels_path)}")
        
        # Load from all paths
        total_loaded = 0
        for path in labels_paths:
            if not path.exists():
                print(f"[WARN] Labels file not found: {path}")
                continue
            
            with path.open("r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if max_samples and total_loaded >= max_samples:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    self.samples.append(json.loads(line))
                    total_loaded += 1
            
            if max_samples and total_loaded >= max_samples:
                break
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        sp = sample["sim_params"]
        
        # Load image
        images = sample.get("images", {})
        img_rel = images.get(self.track) or sample.get("image", "")
        img_path = self.dataset_dir / img_rel
        
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        
        # Get ground truth
        gt_R_m = float(sp["curvature_radius_m"])
        w = float(sp["image_width"])
        h = float(sp["image_height"])
        dx = float(sp.get("center_dx_px", 0.0))
        dy = float(sp.get("center_dy_px", 0.0))
        gt_cx = (w - 1) / 2.0 + dx
        gt_cy = (h - 1) / 2.0 + dy
        
        # Public constants (allowed inputs)
        pixel_size_m = float(sp.get("pixel_size_m", 1e-5))
        wavelength_m = float(sp.get("wavelength_m", 5.5e-7))
        refractive_index = float(sp.get("refractive_index", 1.0))
        
        return {
            "image": image,
            "index": int(sample["index"]),
            "gt_R_m": gt_R_m,
            "gt_cx": gt_cx,
            "gt_cy": gt_cy,
            "pixel_size_m": pixel_size_m,
            "wavelength_m": wavelength_m,
            "refractive_index": refractive_index,
        }


class RegressionHead(nn.Module):
    """Regression head for R, center prediction."""
    
    def __init__(self, in_features: int, hidden_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc_R = nn.Linear(hidden_dim // 2, 1)  # R prediction
        self.fc_center = nn.Linear(hidden_dim // 2, 2)  # center (x, y)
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


def _create_model(model_name: str, input_size: Tuple[int, int] = (512, 512)) -> nn.Module:
    """Create model architecture."""
    if not HAS_TORCH:
        raise ImportError("PyTorch required for deep learning baselines")
    
    # Try to use timm for modern architectures
    try:
        import timm
        if model_name.startswith("resnet"):
            # ResNet family (18, 34, 50, 101, 152)
            depth = int(model_name.replace("resnet", ""))
            backbone = timm.create_model(f"resnet{depth}", pretrained=True, num_classes=0)
            in_features = backbone.num_features
        elif model_name.startswith("efficientnet"):
            # EfficientNet family
            backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            in_features = backbone.num_features
        elif model_name.startswith("vit"):
            # Vision Transformer
            backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            in_features = backbone.num_features
        elif model_name.startswith("convnext"):
            # ConvNeXt
            backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            in_features = backbone.num_features
        elif model_name.startswith("regnet"):
            # RegNet
            backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            in_features = backbone.num_features
        elif model_name.startswith("mobilenet"):
            # MobileNet
            backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            in_features = backbone.num_features
        elif model_name.startswith("densenet"):
            # DenseNet
            backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            in_features = backbone.num_features
        elif model_name.startswith("swin"):
            # Swin Transformer
            backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            in_features = backbone.num_features
        elif model_name.startswith("resnext"):
            # ResNeXt
            backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            in_features = backbone.num_features
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Create wrapper model
        class ModelWrapper(nn.Module):
            def __init__(self, backbone, head):
                super().__init__()
                self.backbone = backbone
                self.head = head
            
            def forward(self, x):
                # Handle different backbone output formats
                if hasattr(self.backbone, "forward_features"):
                    features = self.backbone.forward_features(x)
                    # Global average pooling if needed
                    if features.dim() > 2:
                        features = nn.functional.adaptive_avg_pool2d(features, 1)
                        features = features.flatten(1)
                else:
                    features = self.backbone(x)
                    if features.dim() > 2:
                        features = nn.functional.adaptive_avg_pool2d(features, 1)
                        features = features.flatten(1)
                R, center = self.head(features)
                return R, center
        
        return ModelWrapper(backbone, RegressionHead(in_features))
    except ImportError:
        # Fallback to torchvision
        import torchvision.models as models
        
        if model_name.startswith("resnet"):
            depth = int(model_name.replace("resnet", ""))
            if depth == 18:
                backbone = models.resnet18(pretrained=True)
                in_features = backbone.fc.in_features
                backbone.fc = nn.Identity()
            elif depth == 34:
                backbone = models.resnet34(pretrained=True)
                in_features = backbone.fc.in_features
                backbone.fc = nn.Identity()
            elif depth == 50:
                backbone = models.resnet50(pretrained=True)
                in_features = backbone.fc.in_features
                backbone.fc = nn.Identity()
            else:
                raise ValueError(f"ResNet{depth} not supported in torchvision fallback")
        else:
            raise ValueError(f"Model {model_name} requires timm package")
        
        # Create wrapper model
        class ModelWrapper(nn.Module):
            def __init__(self, backbone, head):
                super().__init__()
                self.backbone = backbone
                self.head = head
            
            def forward(self, x):
                features = self.backbone(x)
                if features.dim() > 2:
                    features = nn.functional.adaptive_avg_pool2d(features, 1)
                features = features.flatten(1)
                R, center = self.head(features)
                return R, center
        
        return ModelWrapper(backbone, RegressionHead(in_features))


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: DLConfig,
) -> Dict[str, Any]:
    """Train model and return training history."""
    device = torch.device(config.device)
    model = model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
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
            
            optimizer.zero_grad()
            pred_R, pred_center = model(images)
            
            loss_R = criterion(pred_R, gt_R)
            loss_center = criterion(pred_center, gt_center)
            loss = loss_R + 0.1 * loss_center  # Weighted combination
            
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
            }, config.save_dir / f"{config.model_name}_best.pth")
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{config.num_epochs}: "
                  f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                  f"Train R MAE: {train_R_mae:.6f}, Val R MAE: {val_R_mae:.6f}")
    
    return history

