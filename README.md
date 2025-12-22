# Newton's Rings Simulation Data Generator

A reproducible, configurable, and labeled data generator for Newton's Rings experiments, designed for top-tier publication-grade research. This project generates PNG images with JSONL labels containing complete physical/imaging/noise parameters, with optional output of thickness/phase ground truth maps.

---

## Features

- **Reproducible**: Configuration + global seed + per-sample seed recorded in JSONL
- **Configurable**: All parameters in YAML with clear physical/imaging meaning and ranges
- **Three-layer complexity**: L0 (ideal interference) → L1 (imaging PSF/illumination) → L2 (Poisson-Gaussian noise/quantization/saturation/occlusion), enabling ablation studies
- **Multi-track output** (v3.0+): Paired RAW, sRGB, and FFT tracks with the same physical ground truth
- **Physics-consistent**: Automatic verification scripts for \(r_m^2\)–\(m\) linearity and \(R\) regression
- **Extensible**: Modular architecture supporting custom light sources, camera models, and constraints
- **Domain-based splits** (v4.0+): Publication-grade benchmark with independent train/val/test splits per domain

---

## Installation

We recommend using a virtual environment (Conda/venv):

```bash
pip install -r requirements.txt
```

### Requirements

- numpy
- Pillow
- PyYAML
- scipy
- tqdm
- alibabacloud-oss-v2 (optional, for cloud storage)

---

## Quick Start

### Basic Dataset Generation

Generate a dataset with default configuration:

```bash
python generate_dataset.py --config configs/newton_rings_default.yaml
```

Output will be in `out/newton_rings_sim/`:
- `images/{train,val,test}/*.png`
- `labels/{train,val,test}.jsonl` (one sample per line with parameters and GT)
- `dataset_config_resolved.yaml` (final resolved configuration for reproducibility)
- (Optional) `maps/{split}/*_t.npy`, `*_phi.npy`, `*_ideal.npy`

### v4.0 Publication-Grade Benchmark (Recommended)

For publication-grade benchmarks with domain-based splits and multi-track output:

```bash
# Mini version for quick validation
python generate_dataset.py --config configs/vis512_v4_publication_grade_mini.yaml

# Full publication-grade dataset
python generate_dataset.py --config configs/vis512_v4_publication_grade.yaml
```

**Output Structure (v4.0)**:
```
out/vis512_v4_publication/
├── images_raw/
│   ├── iid/{train,val,test}/*.png
│   ├── wavelength_shift/{train,val,test}/*.png
│   └── ... (other domains)
├── images_srgb/
│   └── ... (same structure)
├── images_fft_phy/
│   └── ... (same structure)
└── labels/
    └── {domain}/{split}.jsonl
```

**Domains**:
- `iid`: In-distribution baseline domain
- `wavelength_shift`: Wavelength OOD (blue/red shift)
- `bandwidth_extreme`: Bandwidth OOD (laser/narrowband)
- `spectral_shape`: Spectral shape OOD (multipeak)
- `difficulty`: Difficulty OOD (low visibility/SNR)
- `system_variation`: System OOD (camera/optics/ISP/sensor)

### v3.0 Benchmark Dataset

For taxonomy-based OOD splits with paired RAW/sRGB tracks:

```bash
# Taxonomy-tree splits (pure OOD splits)
python generate_dataset.py --config configs/vis512_v3_taxonomy_tree_benchmark.yaml

# Or run the full release pipeline
python tools/release_benchmark.py --config configs/vis512_v3_taxonomy_tree_benchmark.yaml --workers 4
```

---

## Project Structure

```
newton_rings/
├── src/newton_rings/          # Main source code
│   ├── core/                  # Core simulator modules
│   │   ├── simulator_base.py  # Main simulator class
│   │   └── spectral.py        # Spectral processing
│   ├── rendering/             # Rendering pipeline
│   │   ├── params_builder.py  # Parameter building
│   │   ├── constraints.py     # Physical constraints
│   │   ├── single_sample.py   # Single sample rendering
│   │   └── sequence.py       # Sequence rendering
│   ├── camera/                # Camera subsystem
│   │   ├── camera_profiles.py # RGB response curves
│   │   ├── bayer.py          # Bayer CFA & demosaicing
│   │   ├── noise_model.py    # Poisson-Gaussian noise
│   │   ├── isp.py            # ISP processing
│   │   └── sensor_fpn.py    # Fixed pattern noise
│   └── optics/                # Optics subsystem
│       ├── light_sources.py  # SPD light source models
│       ├── psf.py            # Point spread function
│       └── imaging_utils.py  # Illumination/vignetting
├── configs/                   # Configuration files
├── baselines/                 # Baseline methods
├── benchmark/                 # Evaluation framework
├── tools/                     # Utility scripts
└── out/                       # Generated datasets
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed architecture documentation.

---

## Design Principles

- **Interpretable parameters**: Every parameter in YAML has clear physical/imaging meaning and range
- **Three-layer complexity**: L0 (ideal interference) → L1 (imaging PSF/illumination) → L2 (Poisson-Gaussian noise/quantization/saturation/occlusion), enabling ablation studies
- **Reproducible**: Configuration + global seed + per-sample seed recorded in JSONL
- **Extensible**: Can add wave-optical PSF, multi-spectral/finite coherence models, or real camera noise statistics
- **Modular architecture**: Clear separation of concerns with 100% backward compatibility

---

## Physics Consistency Verification

Parse and verify the generated labels for analytical consistency checks (not dependent on image measurements):

```bash
python verify_physics.py --labels out/newton_rings_sim/labels/train.jsonl
```

Output includes:
- \(r_m^2\)–\(m\) linear fit \(R^2\)
- Relative error statistics for curvature radius \(R\) inferred from slope

---

## Benchmark Evaluation

For benchmark evaluation and protocol details, see [benchmark/BENCHMARK.md](benchmark/BENCHMARK.md).

Quick evaluation example:

```bash
# 1) Generate dataset
python generate_dataset.py --config configs/vis512_v4_publication_grade_mini.yaml

# 2) Run baseline
python baselines/run_baseline.py --method radial_fit --dataset_dir out/vis512_v4_publication_mini --output_dir preds_srgb --track srgb

# 3) Evaluate metrics
python benchmark/evaluate.py --dataset_dir out/vis512_v4_publication_mini --pred_dir preds_srgb --output results/eval_srgb.json
```

---

## Usage Examples

### Core Rendering (Recommended for New Code)

```python
from newton_rings.core import NewtonRingsSimulator, ImageSpec
from newton_rings.optics import build_spd
from newton_rings.camera import linear_rgb_to_srgb_uint8
import numpy as np

# Create simulator
img = ImageSpec(height=512, width=512, pixel_size_m=5e-6)
sim = NewtonRingsSimulator(image=img)

# Build parameters
params = {
    'wavelength_m': 5.5e-7,
    'refractive_index': 1.5,
    'curvature_radius_m': 10.0,
    't0_m': 0,
    'phase_offset_rad': 0,
    'visibility': 0.95,
    'vignetting_strength': 0,
    'illumination_gx': 0,
    'illumination_gy': 0,
    'illumination_radial': 0,
}

# Render
rng = np.random.default_rng(42)
img_array, maps = sim.render(params, rng, layer='L2')
```

### Multi-Track Rendering (v3/v4 Protocol)

```python
from newton_rings.core import NewtonRingsSimulator, ImageSpec
import numpy as np

img = ImageSpec(512, 512, 5e-6)
sim = NewtonRingsSimulator(img)

# RAW + sRGB + FFT multi-track
outputs, maps = sim.render_tracks(
    params,
    rng=np.random.default_rng(42),
    tracks=('raw', 'srgb', 'fft_phy'),
    layer='L2'
)

raw_16bit = outputs['raw']      # uint16, 12-bit ADC
srgb_8bit = outputs['srgb']     # uint8, ISP processed
fft_phy = outputs['fft_phy']   # uint8, physics-clean FFT spectrum
metadata = outputs['_meta']     # Camera/light source metadata
```

### Dataset Generation (Backward Compatible)

```python
# Old code still works
from newton_rings import generate_dataset_once_then_split, load_yaml

cfg = load_yaml("configs/vis512_v4_publication_grade_mini.yaml")
generate_dataset_once_then_split(cfg, "out/dataset", workers=4)
```

---

## Citation

If you use this project in your research, please cite:

```bibtex
@software{newton_rings_simulator,
  title = {Newton's Rings Simulation Data Generator},
  author = {School of Science, Cao, TianJin University of Commerce, AIboat project},
  year = {2025},
  url = {https://github.com/your-repo/newton_rings}
}
```

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) - Detailed architecture and design documentation
- [CHANGELOG.md](CHANGELOG.md) - Version history and changes
- [benchmark/BENCHMARK.md](benchmark/BENCHMARK.md) - Benchmark protocol and evaluation framework

---

## License

See [LICENSE](LICENSE) file for details.

---

**School of Science, Cao, TianJin University of Commerce, AIboat project**
