
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from baselines.common.dataset_utils import NewtonRingsDataset, get_default_transforms
from baselines.common.metrics import calculate_metrics, print_metrics
from baselines.common.dl_utils import create_model
from benchmark.logger import BenchmarkLogger
from benchmark.plotting import plot_scatter

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class HardConstraintModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base = base_model
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.base(x)) + 1e-6 # Ensure R > 0

def calculate_physics_loss(pred_R_norm, input_img, meta, device):
    """
    Physics loss based on Newton's Rings intensity formula.
    pred_R_norm: normalized R [0, 1]
    input_img: [B, 3, H, W] or [B, 1, H, W]
    """
    # Denormalize R: [0, 1] -> [0.2, 1.0]
    R = pred_R_norm * 0.8 + 0.2
    
    B, C, H, W = input_img.shape
    wavelength = meta['wavelength'].to(device).float().view(-1, 1, 1, 1)
    n_index = meta['n_index'].to(device).float().view(-1, 1, 1, 1)
    
    # Create coordinate grid
    y = torch.linspace(-1, 1, H, device=device).view(1, 1, H, 1).expand(B, 1, H, W)
    x = torch.linspace(-1, 1, W, device=device).view(1, 1, 1, W).expand(B, 1, H, W)
    
    # Assume center is at 0 (CenterCrop was used)
    # Convert normalized coords [-1, 1] to physical meters based on pixel_size
    # Image size is size=448, pixel_size is usually ~1e-5
    pixel_size = meta['pixel_size'].to(device).float().view(-1, 1, 1, 1)
    r2 = (x**2 + y**2) * (H/2 * pixel_size)**2
    
    # Formula: I = sin^2(pi * n * r^2 / (lambda * R))
    phase = (np.pi * n_index * r2) / (wavelength * R.view(-1, 1, 1, 1) + 1e-9)
    pred_img = torch.sin(phase)**2
    
    # If input is RGB, convert to gray for comparison
    if C == 3:
        input_gray = 0.299 * input_img[:, 0:1] + 0.587 * input_img[:, 1:2] + 0.114 * input_img[:, 2:3]
    else:
        input_gray = input_img
        
    return nn.MSELoss()(pred_img, input_gray)

def run_pinn_baseline(dataset_root, variant="standard", epochs=20, batch_size=16, lr=1e-4, lambda_phys=0.01, mode="rgb"):
    print(f"=== Running PINN Baseline: {variant} ({mode}) ===")
    
    logger = BenchmarkLogger(
        project_root=os.path.join(os.path.dirname(__file__), "../../../"),
        name=f"pinn_{variant}_{mode}",
        config={"variant": variant, "epochs": epochs, "mode": mode}
    )
    
    transform = get_default_transforms(mode=mode)
    train_ds = NewtonRingsDataset(dataset_root, split="train", mode=mode, transform=transform)
    val_ds = NewtonRingsDataset(dataset_root, split="val", mode=mode, transform=transform)
    test_ds = NewtonRingsDataset(dataset_root, split="test", mode=mode, transform=transform)
    
    if len(train_ds) == 0: return

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Base Model
    base_model = create_model("resnet18", pretrained=True)
    
    if variant == "hard_constraint":
        model = HardConstraintModel(base_model)
    elif variant == "standard":
        model = base_model
    # Add more variants (e.g. Fourier features input)
    
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    best_loss = float('inf')
    best_path = os.path.join(logger.get_save_dir(), "best.pth")
    
    def denormalize(x):
        return x * 0.8 + 0.2

    for epoch in range(epochs):
        model.train()
        t_loss = 0
        t_phys = 0
        for x, y, meta in tqdm(train_loader, desc=f"Ep {epoch+1} Train", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1)
            optimizer.zero_grad()
            out = model(x)
            
            loss_data = criterion(out, y)
            loss_phys = calculate_physics_loss(out, x, meta, DEVICE)
            loss = loss_data + lambda_phys * loss_phys
            
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * x.size(0)
            t_phys += loss_phys.item() * x.size(0)
            
        t_loss /= len(train_ds)
        t_phys /= len(train_ds)
        
        model.eval()
        v_loss = 0
        preds, gts = [], []
        with torch.no_grad():
            for x, y, meta in tqdm(val_loader, desc="Val", leave=False):
                x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1)
                out = model(x)
                v_loss += criterion(out, y).item() * x.size(0)
                preds.extend(denormalize(out.cpu().numpy().flatten()))
                gts.extend(denormalize(y.cpu().numpy().flatten()))
        v_loss /= len(val_ds)
        metrics = calculate_metrics(gts, preds)
        
        print(f"Ep {epoch+1}/{epochs} | T: {t_loss:.4f} (Phy: {t_phys:.4f}) | V: {v_loss:.4f} | MAPE: {metrics['mape']:.2%}")
        logger.log_metrics({"train_loss": t_loss, "train_phys": t_phys, "val_loss": v_loss, "val_mape": metrics['mape']}, step=epoch+1)
        
        if v_loss < best_loss:
            best_loss = v_loss
            torch.save(model.state_dict(), best_path)
            
    # Test
    model.load_state_dict(torch.load(best_path))
    model.eval()
    preds, gts, domains = [], [], []
    with torch.no_grad():
        for x, y, meta in tqdm(test_loader, desc="Test"):
            x = x.to(DEVICE)
            out = model(x)
            preds.extend(denormalize(out.cpu().numpy().flatten()))
            gts.extend(denormalize(y.numpy().flatten()))
            domains.extend(meta['domain'])
            
    results = calculate_metrics(gts, preds)
    print("\n--- Final Test Metrics ---")
    for k, v in results.items():
        print(f"{k.upper():10}: {v:.4f}")
    
    plot_scatter(gts, preds, domains, logger.get_save_dir())
    logger.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="../../runs/vis512_final_benchmark")
    parser.add_argument("--variant", default="standard")
    args = parser.parse_args()
    run_pinn_baseline(args.root, args.variant)
