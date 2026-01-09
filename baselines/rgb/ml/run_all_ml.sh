#!/bin/bash
ROOT="/root/autodl-tmp/Newtons_rings/out/vis512_raw"
MODE="raw"

echo "Running HOG + RF..."
python3 ml_framework.py --root $ROOT --feature hog --model rf --mode $MODE --save_dir runs/ml/hog_rf

echo "Running LBP + SVR..."
python3 ml_framework.py --root $ROOT --feature lbp --model svr --mode $MODE --save_dir runs/ml/lbp_svr

echo "Running GLCM + RF..."
python3 ml_framework.py --root $ROOT --feature glcm --model rf --mode $MODE --save_dir runs/ml/glcm_rf

echo "Running Gabor + XGB..."
python3 ml_framework.py --root $ROOT --feature gabor --model xgb --mode $MODE --save_dir runs/ml/gabor_xgb

echo "Running Sobel + Ridge..."
python3 ml_framework.py --root $ROOT --feature sobel --model ridge --mode $MODE --save_dir runs/ml/sobel_ridge

echo "Running FFT + KNN..."
python3 ml_framework.py --root $ROOT --feature fft --model knn --mode $MODE --save_dir runs/ml/fft_knn

echo "Running Combo + XGB..."
python3 ml_framework.py --root $ROOT --feature combo --model xgb --mode $MODE --save_dir runs/ml/combo_xgb

echo "All ML baselines finished."
