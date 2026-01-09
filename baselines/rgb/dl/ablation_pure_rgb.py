from cnn_framework import run_dl_baseline
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Path to dataset root")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--mode", default="rgb")
    args = parser.parse_args()
    
    # Run WITHOUT physics (Ablation)
    run_dl_baseline(args.root, args.model, epochs=args.epochs, use_physics=False, mode=args.mode)
