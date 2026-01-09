#!/bin/bash
ROOT="/root/autodl-tmp/Newtons_rings/out/vis512_raw"
MODE="raw"
EPOCHS=10

echo "Running CNN Architectures..."
python3 resnet18.py --root $ROOT --mode $MODE --epochs $EPOCHS
python3 resnet50.py --root $ROOT --mode $MODE --epochs $EPOCHS
python3 efficientnet_b0.py --root $ROOT --mode $MODE --epochs $EPOCHS
python3 mobilenet_v3.py --root $ROOT --mode $MODE --epochs $EPOCHS

echo "Running Transformers..."
python3 swin_t.py --root $ROOT --mode $MODE --epochs $EPOCHS
python3 vit_b_16.py --root $ROOT --mode $MODE --epochs $EPOCHS

echo "Running PINN Variants..."
python3 pinn_standard.py --root $ROOT --mode $MODE --epochs $EPOCHS
python3 pinn_hard.py --root $ROOT --mode $MODE --epochs $EPOCHS

echo "Running Ablation (No Physics)..."
python3 ablation_pure_rgb.py --root $ROOT --mode $MODE --epochs $EPOCHS --model resnet18

echo "All DL baselines finished."
