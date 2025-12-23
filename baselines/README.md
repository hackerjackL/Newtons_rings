# Baseline Methods for NewtonRingsBench

This directory contains baseline methods for the NewtonRingsBench benchmark. All methods implement the `BaselineMethod` protocol and can be used with `tools/run_probes.py` or `baselines/run_baseline.py`.

## Available Methods

### 1. RadialFitBaseline (`radial_fit`)

**Description**: Radial profile + peak detection + linear fit of r² vs m.

**Method**:
- Coarse center search around image center (optional)
- Radial profile computation (azimuthal average)
- Peak detection on background-subtracted profile
- Linear fit of r² vs ring index to estimate R

**Parameters**:
- `r_min`: Minimum radius for ring detection (default: 12)
- `r_max`: Maximum radius for ring detection (default: 240)
- `k_fit`: Number of rings to use for R estimation (default: 15)
- `center_search`: Enable center search (default: True)
- `smooth_sigma`: Profile smoothing sigma (default: 1.2)
- `bg_sigma`: Background subtraction sigma (default: 18.0)

**Usage**:
```bash
python tools/run_probes.py \
  --dataset_dir out/vis512_v4_publication_mini \
  --methods radial_fit \
  --track srgb
```

---

### 2. HoughCirclesBaseline (`hough_circles`)

**Description**: OpenCV Hough transform circle detection.

**Method**:
- Uses `cv2.HoughCircles` to detect circular rings
- Estimates center from weighted average of detected circles
- Estimates R from ring radii using r² vs m linear fit

**Dependencies**: Requires `opencv-python` (install with `pip install opencv-python`)

**Parameters**:
- `min_radius`: Minimum circle radius (default: 10)
- `max_radius`: Maximum circle radius (default: 250)
- `param1`: Upper threshold for edge detection (default: 50.0)
- `param2`: Accumulator threshold for center detection (default: 30.0)
- `min_distance`: Minimum distance between circle centers (default: 10)
- `k_fit`: Number of rings to use for R estimation (default: 15)

**Usage**:
```bash
python tools/run_probes.py \
  --dataset_dir out/vis512_v4_publication_mini \
  --methods hough_circles \
  --track srgb
```

---

### 3. FFTAnalysisBaseline (`fft_analysis`)

**Description**: FFT-based frequency domain analysis.

**Method**:
- Computes radial power spectrum using FFT
- Detects ring spacing from dominant frequency peak
- Estimates ring radii from spacing
- Estimates R from ring radii using r² vs m linear fit

**Parameters**:
- `r_min`: Minimum radius for analysis (default: 12)
- `r_max`: Maximum radius for analysis (default: 240)
- `k_fit`: Number of rings to use for R estimation (default: 15)
- `center_search`: Enable center search (default: True)
- `spectrum_prominence`: Minimum prominence for peak detection (default: 0.1)
- `max_rings`: Maximum number of rings to estimate (default: 25)

**Usage**:
```bash
python tools/run_probes.py \
  --dataset_dir out/vis512_v4_publication_mini \
  --methods fft_analysis \
  --track srgb
```

---

### 4. LeastSquaresFitBaseline (`least_squares_fit`)

**Description**: Direct least-squares fitting of r² vs m.

**Method**:
- Detects ring radii using radial profile + peak detection
- Directly fits r² vs m (ring order) using least squares
- Estimates R from the fitted slope
- More direct than radial_fit, uses all detected rings for fitting

**Parameters**:
- `r_min`: Minimum radius for ring detection (default: 12)
- `r_max`: Maximum radius for ring detection (default: 240)
- `center_search`: Enable center search (default: True)
- `k_fit`: Number of rings to use if `use_all_rings=False` (default: 15)
- `use_all_rings`: Use all detected rings for fitting (default: True)
- `min_rings_for_fit`: Minimum number of rings required (default: 3)

**Usage**:
```bash
python tools/run_probes.py \
  --dataset_dir out/vis512_v4_publication_mini \
  --methods least_squares_fit \
  --track srgb
```

---

## Running Multiple Methods

You can run multiple methods in a single command:

```bash
python tools/run_probes.py \
  --dataset_dir out/vis512_v4_publication_mini \
  --methods radial_fit,hough_circles,fft_analysis,least_squares_fit \
  --track srgb \
  --out_dir runs/probes_all
```

## Testing

Run the test script to verify all methods work:

```bash
python baselines/test_baselines.py
```

## Adding New Methods

To add a new baseline method:

1. Create a new file in `baselines/` (e.g., `baselines/my_method.py`)
2. Implement the `BaselineMethod` protocol:
   - `name` property (str)
   - `predict_single()` method returning `Prediction`
3. Import and register in:
   - `baselines/__init__.py`
   - `tools/run_probes.py` (in `_get_method()`)
   - `baselines/run_baseline.py` (in `_get_method()`)

See existing methods for examples.

