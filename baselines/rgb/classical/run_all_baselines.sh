#!/bin/bash
ROOT="/root/autodl-tmp/Newtons_rings/out/vis512_hard"
SCRIPTS_DIR="/root/autodl-tmp/Newtons_rings/baselines/rgb/classical"
SAVE_ROOT="/root/autodl-tmp/Newtons_rings/runs/hard"

echo "Starting all classical baselines on HARD dataset..."

# 1. FFT Analysis
echo "Running FFT Analysis..."
python $SCRIPTS_DIR/fft_analysis.py --root $ROOT --save_dir $SAVE_ROOT/FFT_Analysis

# 2. LSF
echo "Running LSF..."
python $SCRIPTS_DIR/least_squares_fit.py --root $ROOT --save_dir $SAVE_ROOT/Least_Squares_Fit

# 3. Template Matching
echo "Running Template Matching..."
python $SCRIPTS_DIR/template_matching.py --root $ROOT --save_dir $SAVE_ROOT/Template_Matching

# 4. Hough Transform
echo "Running Hough Transform..."
python $SCRIPTS_DIR/hough_transform.py --root $ROOT --save_dir $SAVE_ROOT/Hough_Transform

# 5. Threshold Area
echo "Running Threshold Area..."
python $SCRIPTS_DIR/threshold_area.py --root $ROOT --save_dir $SAVE_ROOT/Threshold_Area

# 6. Edge Fitting
echo "Running Edge Fitting..."
python $SCRIPTS_DIR/edge_fitting.py --root $ROOT --save_dir $SAVE_ROOT/Edge_Fitting

# 7. Radial Profile
echo "Running Radial Profile..."
python $SCRIPTS_DIR/radial_profile.py --root $ROOT --save_dir $SAVE_ROOT/Radial_Profile

echo "All baselines completed."
