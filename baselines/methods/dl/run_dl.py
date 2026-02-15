
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm
import numpy as np
import argparse
import json
import random

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from baselines.common.dataset import NewtonRingsDataset, get_default_transforms
from benchmark.metrics import calculate_metrics, print_metrics
from baselines.common.dl_utils import create_model
from benchmark.logger import BenchmarkLogger
from benchmark.plotting import plot_scatter, plot_residuals

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def run_dl_baseline(dataset_root, model_name, epochs=20, batch_size=16, lr=1e-3, pretrained=True, mode="rgb", input_size=448, target_range=None, seed=42, save_dir=None):
    set_seed(seed)
    
    exp_name = f"{model_name}_{mode}_pt{int(pretrained)}_decoupled"
    print(f"=== Running DL Baseline (Physics-Decoupled): {exp_name} (Seed: {seed}) ===")
    
    transform = get_default_transforms(mode=mode, size=input_size)
    
    # Support multiple dataset roots (comma-separated)
    roots = [r.strip() for r in dataset_root.split(",")]
    
    if len(roots) > 1:
        print(f"--- Multi-Dataset Training Enabled: Loading {len(roots)} datasets ---")
        train_list, val_list, test_list = [], [], []
        
        # Load the first dataset to establish the reference target_range
        first_train = NewtonRingsDataset(roots[0], split="train", mode=mode, transform=transform, target_range=target_range, image_size=input_size)
        resolved_target_range = first_train.target_range
        train_list.append(first_train)
        
        # Load all other datasets using the SAME target_range for consistency
        for r in roots[1:]:
            train_list.append(NewtonRingsDataset(r, split="train", mode=mode, transform=transform, target_range=resolved_target_range, image_size=input_size))
        
        for r in roots:
            val_list.append(NewtonRingsDataset(r, split="val", mode=mode, transform=transform, target_range=resolved_target_range, image_size=input_size))
            test_list.append(NewtonRingsDataset(r, split="test", mode=mode, transform=transform, target_range=resolved_target_range, image_size=input_size))
            
        train_ds = ConcatDataset(train_list)
        val_ds = ConcatDataset(val_list)
        test_ds = ConcatDataset(test_list)
    else:
        # Standard Single-Dataset Training (Legacy/Default)
        train_ds = NewtonRingsDataset(roots[0], split="train", mode=mode, transform=transform, target_range=target_range, image_size=input_size)
        resolved_target_range = train_ds.target_range
        val_ds = NewtonRingsDataset(roots[0], split="val", mode=mode, transform=transform, target_range=resolved_target_range, image_size=input_size)
        test_ds = NewtonRingsDataset(roots[0], split="test", mode=mode, transform=transform, target_range=resolved_target_range, image_size=input_size)
    
    print(f"Using target_range: {resolved_target_range}")

    logger = BenchmarkLogger(
        project_root=os.path.join(os.path.dirname(__file__), "../../../"),
        name=exp_name,
        config={"model": model_name, "epochs": epochs, "lr": lr, "mode": mode, "decoupled": True, "input_size": input_size, "target_range": resolved_target_range, "seed": seed},
        save_dir=save_dir
    )
    
    if len(train_ds) == 0: 
        print(f"No training data found in {dataset_root}")
        return

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # Determine input channels dynamically from the dataset
    dummy_img, _, _ = train_ds[0]
    in_channels = dummy_img.shape[0]
    print(f"Detected input channels: {in_channels} (Mode: {mode})")

    if "fno" in model_name:
         from baselines.common.fno_model import FNO2d
         # Increase modes to capture higher frequency interference fringes
         # modes1=32, modes2=32 for better spectral resolution
         model = FNO2d(modes1=32, modes2=32, width=64, in_channels=in_channels).to(DEVICE)
         # FNO needs a smaller learning rate and longer warmup
         lr = lr * 0.1
         print(f"FNO Detected: Setting modes to 32 and lowering learning rate to {lr}")
    else:
        model = create_model(model_name, pretrained, in_channels=in_channels, output_dim=1).to(DEVICE)
    
    # Adjust LR for sensitive models
    if any(m in model_name for m in ["convnext", "swin", "vit"]):
        lr = lr * 0.1
        print(f"Lowering learning rate to {lr} for {model_name}")

    # Use AdamW for all models (Academic standard)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        
    # Standard Cosine Scheduler with Warmup (Academic standard)
    # Warmup for first 5 epochs
    warmup_epochs = 5
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        return 0.5 * (1.0 + np.cos(np.pi * (epoch - warmup_epochs) / (epochs - warmup_epochs)))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.SmoothL1Loss()
    
    best_loss = float('inf')
    best_path = os.path.join(logger.get_save_dir(), "best.pth")
    
    t_min, t_max = resolved_target_range
    
    def denormalize(x):
        # xi_min, xi_max = 2.0, 6.0
        log_xi = x * (6.0 - 2.0) + 2.0
        return 10**log_xi

    def get_physics_vec(meta):
        # The core physical invariant for Newton's Rings is: xi = (R * lambda) / d^2
        # where R is curvature, lambda is wavelength, d is pixel size.
        # We want the model to learn the relationship between image patterns and this invariant.
        
        # Instead of late fusion, we will provide the 'scale factor' (d^2 / lambda)
        # to help the model decode the physical R from the visual pattern.
        
        # Normalized wavelength (approx 300nm to 800nm)
        wave = (meta['wavelength'] - 300e-9) / (500e-9)
        # n_index is usually 1.0 to 1.8
        n_idx = (meta['n_index'] - 1.0) / 0.8
        
        # EFFECTIVE pixel size (accounting for the actual scale applied in dataset)
        eff_pix = meta['pixel_size'] / meta['effective_scale']
        pix_norm = (eff_pix - 1.0e-6) / (49.0e-6)
        
        return torch.stack([wave, n_idx, pix_norm], dim=1).to(DEVICE).float()

    # Use Automatic Mixed Precision (AMP) for 2x speedup (Disabled for FNO due to complex grad support)
    use_amp = "fno" not in model_name
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    for epoch in range(epochs):
        model.train()
        t_loss = 0
        for x, y, meta in tqdm(train_loader, desc=f"Ep {epoch+1} Train", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1).float()
            # Normalized wavelength for MTL reconstruction loss
            wave_gt = ((meta['wavelength'] - 300e-9) / (500e-9)).to(DEVICE).unsqueeze(1).float()
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=use_amp):
                p_gt = get_physics_vec(meta) # Target for reconstruction [B, 3]
                
                # Decoupled Architecture: AI only sees the image
                out, pred_p = model(x)
                
                # Main Loss: xi regression
                loss_radius = criterion(out, y)
                # Auxiliary Loss: Physics reconstruction
                loss_physics = criterion(pred_p, p_gt)
                
                loss = loss_radius + 0.1 * loss_physics
                
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            
            t_loss += loss.item() * x.size(0)
        t_loss /= len(train_ds)
        scheduler.step()
        
        model.eval()
        v_loss = 0
        preds, gts = [], []
        with torch.no_grad():
            for x, y, meta in tqdm(val_loader, desc="Val", leave=False):
                x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1).float()
                
                with torch.amp.autocast('cuda'):
                    out, _ = model(x)
                
                v_loss += criterion(out, y).item() * x.size(0)
                
                # Calculate MAPE based on R, not xi
                pred_xi = denormalize(out.detach().cpu().numpy().flatten())
                gt_xi = denormalize(y.cpu().numpy().flatten())
                
                # Convert back to R for MAPE calculation: R = xi_scaled * n * (d')^2 / lambda
                # where d' = d / effective_scale
                pix = meta['pixel_size'].numpy() / meta['effective_scale'].numpy()
                wave = meta['wavelength'].numpy()
                n_idx = meta['n_index'].numpy()
                pred_r = pred_xi * n_idx * (pix**2) / wave
                gt_r = gt_xi * n_idx * (pix**2) / wave
                
                preds.extend(pred_r.tolist())
                gts.extend(gt_r.tolist())
        v_loss /= len(val_ds)
        metrics = calculate_metrics(gts, preds)
        
        curr_lr = optimizer.param_groups[0]['lr']
        print(f"Ep {epoch+1}/{epochs} | T: {t_loss:.4f} | V: {v_loss:.4f} | MAPE: {metrics['mape']:.2%} | LR: {curr_lr:.6f}")
        logger.log_metrics({"train_loss": t_loss, "val_loss": v_loss, "val_mape": metrics['mape']}, step=epoch+1)
        
        if v_loss < best_loss:
            best_loss = v_loss
            torch.save(model.state_dict(), best_path)
            
    # Test
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path))
    model.eval()
    preds, gts, domains = [], [], []
    with torch.no_grad():
        for x, y, meta in tqdm(test_loader, desc="Test"):
            x = x.to(DEVICE).float()
            
            with torch.amp.autocast('cuda'):
                out, _ = model(x)
            # Calculate MAPE based on R, not xi
            pred_xi = denormalize(out.detach().cpu().numpy().flatten())
            gt_xi = denormalize(y.numpy().flatten())
            
            # Convert back to R for MAPE calculation: R = xi_scaled * n * (d')^2 / lambda
            # where d' = d / effective_scale
            pix = meta['pixel_size'].numpy() / meta['effective_scale'].numpy()
            wave = meta['wavelength'].numpy()
            n_idx = meta['n_index'].numpy()
            pred_r = pred_xi * n_idx * (pix**2) / wave
            gt_r = gt_xi * n_idx * (pix**2) / wave
            
            preds.extend(pred_r.tolist())
            gts.extend(gt_r.tolist())
            domains.extend(meta['domain'])

    results = calculate_metrics(gts, preds)
    print("\n--- Final Test Metrics ---")
    for k, v in results.items():
        print(f"{k.upper():10}: {v:.4f}")
    
    # Save test results
    test_results = {
        "metrics": {k: float(v) for k, v in results.items()},
        "predictions": [float(x) for x in preds],
        "ground_truth": [float(x) for x in gts],
        "domains": domains,
        "config": {
            "model": model_name,
            "mode": mode,
            "epochs": epochs,
            "decoupled": True,
            "target_range": [float(x) for x in resolved_target_range]
        }
    }
    with open(os.path.join(logger.get_save_dir(), "test_results.json"), "w") as f:
        json.dump(test_results, f, indent=4)

    plot_scatter(gts, preds, domains, logger.get_save_dir())
    plot_residuals(gts, preds, domains, logger.get_save_dir())
    logger.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified DL Baseline Runner for Newton's Rings")
    parser.add_argument("--root", type=str, required=True, help="Path to dataset root (e.g. runs/vis512_final_benchmark)")
    parser.add_argument("--model", type=str, default="resnet18", choices=[
        "resnet18", "resnet34", "efficientnet_b0", "mobilenet_v3", 
        "shufflenet_v2", "mnasnet", "squeezenet", "densenet121", 
        "convnext_tiny", "regnet_y_400mf", "vit_b_16", "swin_t", "mlp_mixer",
        "fno"
    ], help="Model architecture")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--mode", type=str, default="rgb", help="Data mode: rgb, gray, linear_rgb, raw")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained ImageNet weights")
    parser.add_argument("--no_pretrained", action="store_false", dest="pretrained", help="Do not use pretrained weights")
    parser.add_argument("--target_min", type=float, default=None, help="Minimum target value for normalization (overrides manifest)")
    parser.add_argument("--target_max", type=float, default=None, help="Maximum target value for normalization (overrides manifest)")
    parser.add_argument("--save_dir", type=str, default=None, help="Optional custom save directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    target_range = None
    if args.target_min is not None and args.target_max is not None:
        target_range = (args.target_min, args.target_max)
    
    run_dl_baseline(
        args.root, 
        args.model, 
        epochs=args.epochs, 
        batch_size=args.batch_size,
        lr=args.lr,
        mode=args.mode, 
        pretrained=args.pretrained,
        target_range=target_range,
        seed=args.seed,
        save_dir=args.save_dir
    )
