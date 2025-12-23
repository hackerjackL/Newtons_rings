#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train Deep Learning Baseline

Trains a deep learning model for Newton Rings benchmark.
All models follow the protocol: only image + public constants as input.

Usage:
    python baselines/train_dl_baseline.py \
      --model_name resnet18 \
      --dataset_dir out/vis512_v4_publication_mini \
      --output_dir runs/dl_models/resnet18
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[ERROR] PyTorch required. Install with: pip install torch torchvision")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.dl_framework import (
    DLConfig,
    NewtonRingsDataset,
    _create_model,
    train_model,
)
from tools.experiment_design import ExperimentRecorder
import torchvision.transforms as transforms


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Deep Learning Baseline")
    parser.add_argument("--model_name", type=str, required=True,
                       help="Model name (e.g., resnet18, efficientnet_b0, vit_base_patch16_224)")
    parser.add_argument("--dataset_dir", type=str, required=True,
                       help="Dataset directory")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for trained model")
    parser.add_argument("--track", type=str, default="srgb",
                       choices=["srgb", "raw"],
                       help="Image track to use")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--input_size", type=int, nargs=2, default=[512, 512],
                       help="Input image size (height width)")
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None,
                       help="Device (cuda/cpu, default: auto)")
    parser.add_argument("--train_labels", type=str, default=None,
                       help="Path to training labels file (default: labels/train.jsonl)")
    parser.add_argument("--val_labels", type=str, default=None,
                       help="Path to validation labels file (default: labels/val.jsonl)")
    parser.add_argument("--domains", type=str, nargs="+", default=None,
                       help="List of domains to load (v4.0 format, e.g., iid wavelength_shift). "
                            "If provided, will load {domain}_train.jsonl and {domain}_val.jsonl files. "
                            "Overrides --train_labels and --val_labels.")
    
    args = parser.parse_args()
    
    # Setup
    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    # Set random seed
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.random_seed)
    import numpy as np
    np.random.seed(args.random_seed)
    
    # Create model
    print(f"[INFO] Creating model: {args.model_name}")
    try:
        model = _create_model(args.model_name, tuple(args.input_size))
        print(f"  [OK] Model created")
    except Exception as e:
        print(f"  [ERROR] Failed to create model: {e}")
        sys.exit(1)
    
    # Create datasets
    print("[INFO] Creating datasets...")
    transform = transforms.Compose([
        transforms.Resize(tuple(args.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Determine labels paths
    if args.domains:
        # v4.0 domain structure: load multiple domains
        print(f"[INFO] Loading data from domains: {args.domains}")
        # Create dummy paths to indicate split type
        train_split_path = dataset_dir / "labels" / "train.jsonl"  # Dummy, only used to infer split name
        val_split_path = dataset_dir / "labels" / "val.jsonl"  # Dummy, only used to infer split name
        
        train_dataset = NewtonRingsDataset(
            labels_path=train_split_path,  # Used to infer split="train"
            dataset_dir=dataset_dir,
            track=args.track,
            transform=transform,
            domains=args.domains
        )
        val_dataset = NewtonRingsDataset(
            labels_path=val_split_path,  # Used to infer split="val"
            dataset_dir=dataset_dir,
            track=args.track,
            transform=transform,
            domains=args.domains
        ) if (dataset_dir / "labels" / f"{args.domains[0]}_val.jsonl").exists() else None
    else:
        # Legacy: single labels file
        if args.train_labels:
            train_labels = Path(args.train_labels)
        else:
            train_labels = dataset_dir / "labels" / "train.jsonl"
        
        if args.val_labels:
            val_labels = Path(args.val_labels)
        else:
            val_labels = dataset_dir / "labels" / "val.jsonl"
        
        if not train_labels.exists():
            print(f"[ERROR] Training labels not found: {train_labels}")
            sys.exit(1)
        
        train_dataset = NewtonRingsDataset(train_labels, dataset_dir, track=args.track, transform=transform)
        val_dataset = NewtonRingsDataset(val_labels, dataset_dir, track=args.track, transform=transform) if val_labels.exists() else None
    
    print(f"  [OK] Train dataset: {len(train_dataset)} samples")
    if val_dataset:
        print(f"  [OK] Val dataset: {len(val_dataset)} samples")
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True if device == "cuda" else False
    )
    
    val_loader = None
    if val_dataset:
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True if device == "cuda" else False
        )
    else:
        # Use train split for validation if no val split
        val_loader = train_loader
    
    # Create config
    config = DLConfig(
        model_name=args.model_name,
        input_size=tuple(args.input_size),
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        weight_decay=args.weight_decay,
        device=device,
        save_dir=output_dir,
        seed=args.random_seed,
    )
    
    # Record experiment
    recorder = ExperimentRecorder(output_dir / "experiments")
    exp_config = recorder.record_experiment(
        method_name=args.model_name,
        hyperparameters={
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "num_epochs": args.num_epochs,
            "weight_decay": args.weight_decay,
            "input_size": args.input_size,
        },
        dataset_config={
            "dataset_dir": str(dataset_dir),
            "track": args.track,
        },
        random_seed=args.random_seed,
        notes=f"Training {args.model_name} baseline"
    )
    print(f"[INFO] Experiment recorded: {exp_config.experiment_id}")
    
    # Train
    print("[INFO] Starting training...")
    try:
        history = train_model(model, train_loader, val_loader, config)
        
        # Save training history
        history_path = output_dir / "training_history.json"
        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        print(f"  [OK] Training history saved: {history_path}")
        
        # Link result
        recorder.link_result(exp_config, history_path)
        
    except Exception as e:
        print(f"  [ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print(f"\n[DONE] Model trained and saved to: {output_dir}")


if __name__ == "__main__":
    main()

