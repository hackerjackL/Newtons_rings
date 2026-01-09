from ml_framework import run_ml_baseline
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--save_dir", default="runs/ml_default")
    parser.add_argument("--mode", default="rgb")
    args = parser.parse_args()
    
    run_ml_baseline(args.root, "combo", "xgb", save_dir=args.save_dir, mode=args.mode)
