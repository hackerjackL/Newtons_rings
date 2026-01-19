
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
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

def run_dl_baseline(dataset_root, model_name, epochs=20, batch_size=16, lr=1e-3, pretrained=True, mode="rgb", use_physics=True, input_size=448, target_range=(0.2, 1.0), seed=42):
    set_seed(seed)
    
    exp_name = f"{model_name}_{mode}_pt{int(pretrained)}_phy{int(use_physics)}"
    status = "Physics-Conditioned" if use_physics else "Pure Image"
    print(f"=== Running DL Baseline ({status}): {exp_name} (Seed: {seed}) ===")
    
    logger = BenchmarkLogger(
        project_root=os.path.join(os.path.dirname(__file__), "../../../"),
        name=exp_name,
        config={"model": model_name, "epochs": epochs, "lr": lr, "mode": mode, "physics": use_physics, "input_size": input_size, "target_range": target_range, "seed": seed}
    )
    
    transform = get_default_transforms(mode=mode, size=input_size)
    # Pass target_range to Dataset
    train_ds = NewtonRingsDataset(dataset_root, split="train", mode=mode, transform=transform, target_range=target_range)
    val_ds = NewtonRingsDataset(dataset_root, split="val", mode=mode, transform=transform, target_range=target_range)
    test_ds = NewtonRingsDataset(dataset_root, split="test", mode=mode, transform=transform, target_range=target_range)
    
    if len(train_ds) == 0: 
        print(f"No training data found in {dataset_root}")
        return

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Determine input channels dynamically
    in_channels = 3
    if mode in ["gray", "linear_gray"]:
        in_channels = 1
    elif mode == "raw":
        if not pretrained:
             dummy, _, _ = train_ds[0]
             in_channels = dummy.shape[0]
        else:
             in_channels = 3 # Pretrained models expect 3

    model = create_model(model_name, pretrained, in_channels=in_channels, use_physics=use_physics).to(DEVICE)
    
    # Use AdamW for Transformers, Adam for others
    if "swin" in model_name or "vit" in model_name:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.SmoothL1Loss()
    
    best_loss = float('inf')
    best_path = os.path.join(logger.get_save_dir(), "best.pth")
    
    t_min, t_max = target_range
    
    def denormalize(x):
        return x * (t_max - t_min) + t_min

    def get_physics_vec(meta, h=448, w=448):
        # Normalize wavelength (approx 400nm to 700nm)
        wave = (meta['wavelength'] - 300e-9) / (500e-9)
        # n_index is usually 1.0 to 1.8
        n_idx = (meta['n_index'] - 1.0) / 0.8
        
        batch_size = wave.size(0)
        p_map = torch.zeros((batch_size, 2, h, w), device=DEVICE, dtype=torch.float32)
        p_map[:, 0, :, :] = wave.view(-1, 1, 1)
        p_map[:, 1, :, :] = n_idx.view(-1, 1, 1)
        return p_map

    for epoch in range(epochs):
        model.train()
        t_loss = 0
        for x, y, meta in tqdm(train_loader, desc=f"Ep {epoch+1} Train", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1)
            
            if model_name == "vit_b_16":
                x = nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
            
            optimizer.zero_grad()
            if use_physics:
                p = get_physics_vec(meta, x.size(2), x.size(3))
                out = model(x, p)
            else:
                out = model(x)
            loss = criterion(out, y)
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
                x, y = x.to(DEVICE), y.to(DEVICE).unsqueeze(1)
                
                if model_name == "vit_b_16":
                    x = nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
                
                if use_physics:
                    p = get_physics_vec(meta, x.size(2), x.size(3))
                    out = model(x, p)
                else:
                    out = model(x)
                v_loss += criterion(out, y).item() * x.size(0)
                preds.extend(denormalize(out.cpu().numpy().flatten()))
                gts.extend(denormalize(y.cpu().numpy().flatten()))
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
            x = x.to(DEVICE)
            
            if model_name == "vit_b_16":
                x = nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
            
            if use_physics:
                p = get_physics_vec(meta, x.size(2), x.size(3))
                out = model(x, p)
            else:
                out = model(x)
            preds.extend(denormalize(out.cpu().numpy().flatten()))
            gts.extend(denormalize(y.numpy().flatten()))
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
            "epochs": epochs,
            "use_physics": use_physics,
            "target_range": target_range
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
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "efficientnet_b0", "mobilenet_v3", "vit_b_16", "swin_t", "mlp_mixer"], help="Model architecture")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--mode", type=str, default="rgb", help="Data mode: rgb, gray, linear_rgb, raw")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained ImageNet weights")
    parser.add_argument("--no_pretrained", action="store_false", dest="pretrained", help="Do not use pretrained weights")
    parser.add_argument("--use_physics", action="store_true", help="Enable Physics-Informed mode (input concatenation)")
    parser.add_argument("--target_min", type=float, default=0.2, help="Minimum target value for normalization")
    parser.add_argument("--target_max", type=float, default=1.0, help="Maximum target value for normalization")
    parser.add_argument("--save_dir", type=str, default=None, help="Optional custom save directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    target_range = (args.target_min, args.target_max)
    
    run_dl_baseline(
        args.root, 
        args.model, 
        epochs=args.epochs, 
        batch_size=args.batch_size,
        lr=args.lr,
        mode=args.mode, 
        pretrained=args.pretrained,
        use_physics=args.use_physics,
        target_range=target_range,
        seed=args.seed
    )
    
    # If save_dir is provided, move the results (compatible with old scripts)
    if args.save_dir:
        exp_name = f"{args.model}_{args.mode}_pt{int(args.pretrained)}_phy{int(args.use_physics)}"
        src = os.path.join(os.path.dirname(__file__), "../../../runs", exp_name)
        dst = args.save_dir
        if os.path.exists(src):
            import shutil
            if os.path.exists(dst):
                shutil.rmtree(dst)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)
            print(f"Moved results from {src} to {dst}")
