"""
Training script for Physics-Informed Neural Network (PINN) baselines.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torchvision.transforms as transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.dl_framework import DLConfig, NewtonRingsDataset, train_model
from baselines.pinn_framework import create_pinn_model, train_pinn_model


def train_pinn_baseline(
    model_name: str,
    variant: str,
    train_labels_path: Path,
    val_labels_path: Path,
    dataset_dir: Path,
    track: str = "srgb",
    save_dir: Path = Path("runs/pinn_models"),
    input_size: tuple[int, int] = (512, 512),
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    num_epochs: int = 50,
    physics_weight: float = 0.1,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Path:
    """Train PINN baseline model."""
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Create datasets
    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = NewtonRingsDataset(
        labels_path=train_labels_path,
        dataset_dir=dataset_dir,
        track=track,
        transform=transform,
    )
    
    val_dataset = NewtonRingsDataset(
        labels_path=val_labels_path,
        dataset_dir=dataset_dir,
        track=track,
        transform=transform,
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create model
    model = create_pinn_model(model_name, variant, input_size)
    
    # Create config
    config = DLConfig(
        model_name=f"{model_name}_{variant}",
        input_size=input_size,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        device=device,
        save_dir=save_dir,
    )
    
    # Train
    print(f"\nTraining PINN: {model_name} ({variant})")
    history = train_pinn_model(
        model,
        train_loader,
        val_loader,
        config,
        physics_weight=physics_weight,
    )
    
    model_path = save_dir / f"pinn_{model_name}_{variant}_best.pth"
    print(f"\nModel saved to: {model_path}")
    return model_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True,
                        help="Backbone model: resnet18, efficientnet_b0, vit_base, etc.")
    parser.add_argument("--variant", type=str, required=True,
                        choices=["standard", "hard_constraint", "fourier", "radial_aware",
                                "multi_scale", "attention", "hybrid"])
    parser.add_argument("--train_labels", type=Path, required=True)
    parser.add_argument("--val_labels", type=Path, required=True)
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--track", type=str, default="srgb")
    parser.add_argument("--save_dir", type=Path, default=Path("runs/pinn_models"))
    parser.add_argument("--input_size", type=int, nargs=2, default=[512, 512])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--physics_weight", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    train_pinn_baseline(
        model_name=args.model_name,
        variant=args.variant,
        train_labels_path=args.train_labels,
        val_labels_path=args.val_labels,
        dataset_dir=args.dataset_dir,
        track=args.track,
        save_dir=args.save_dir,
        input_size=tuple(args.input_size),
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        physics_weight=args.physics_weight,
        device=args.device,
    )

