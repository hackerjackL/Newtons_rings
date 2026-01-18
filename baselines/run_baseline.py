
import argparse
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from baselines.rgb.dl.cnn_framework import run_dl_baseline
from baselines.rgb.ml.ml_framework import run_ml_baseline

def main():
    parser = argparse.ArgumentParser(description="Unified Baseline Runner")
    subparsers = parser.add_subparsers(dest="category", required=True, help="Baseline category")
    
    # Deep Learning Parser
    dl_parser = subparsers.add_parser("dl", help="Run Deep Learning Baseline")
    dl_parser.add_argument("--root", required=True, help="Dataset root directory")
    dl_parser.add_argument("--model", required=True, help="Model name (e.g., resnet18, vit_b_16)")
    dl_parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    dl_parser.add_argument("--mode", default="rgb", help="Input mode (rgb, gray, raw)")
    dl_parser.add_argument("--no_pretrained", action="store_true", help="Disable pretrained weights")
    dl_parser.add_argument("--use_physics", action="store_true", help="Enable Physics-Informed loss/features")
    dl_parser.add_argument("--input_size", type=int, default=448, help="Input resolution")
    
    # Machine Learning Parser
    ml_parser = subparsers.add_parser("ml", help="Run Classic ML Baseline")
    ml_parser.add_argument("--root", required=True, help="Dataset root directory")
    ml_parser.add_argument("--feature", required=True, help="Feature extractor (hog, lbp, fft, sobel, glcm, gabor)")
    ml_parser.add_argument("--model", required=True, help="Regressor (rf, svr, ridge, xgb, knn)")
    ml_parser.add_argument("--split", default="test", help="Data split to evaluate on")
    ml_parser.add_argument("--save_dir", default="results", help="Directory to save results")
    
    args = parser.parse_args()
    
    if args.category == "dl":
        print(f"Starting DL Baseline: {args.model}")
        run_dl_baseline(
            dataset_root=args.root, 
            model_name=args.model, 
            epochs=args.epochs, 
            pretrained=not args.no_pretrained,
            mode=args.mode,
            use_physics=args.use_physics,
            input_size=args.input_size
        )
    elif args.category == "ml":
        print(f"Starting ML Baseline: {args.feature} + {args.model}")
        run_ml_baseline(
            root_dir=args.root,
            feature_name=args.feature,
            model_name=args.model,
            split_name=args.split,
            save_dir=args.save_dir
        )

if __name__ == "__main__":
    main()
