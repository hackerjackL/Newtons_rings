# Project Architecture: Newton's Rings Simulation Engine

This document provides a detailed technical overview of the Newton's Rings simulation engine, covering its physical foundations, software design, and the multi-layer rendering pipeline.

---

## 1. Physics Foundations

The core of the simulation is based on the principles of **wave interference** in thin films. Newton's Rings occur when light reflects between a spherical surface and an adjacent flat surface.

### 1.1 Interference Model (L0)
The ideal interference intensity $I$ at a point $(x, y)$ is governed by the phase difference $\phi$ between the two reflecting waves.

**General Thickness Formula:**
The air gap thickness $t$ at $(x, y)$ is modeled as:
$$t(x, y) = t_0 + \frac{(x-x_c)^2}{2R_x} + \frac{(y-y_c)^2}{2R_y} + \text{tilt}_x \cdot (x-x_c) + \text{tilt}_y \cdot (y-y_c)$$
Where:
- $(x_c, y_c)$: Center of the ring pattern.
- $t_0$: Minimum gap thickness at the contact point.
- $R_x, R_y$: Curvature radii in $x$ and $y$ directions (supporting astigmatism).
- $\text{tilt}_x, \text{tilt}_y$: Local surface tilts.

**Intensity Calculation:**
For a single wavelength $\lambda$:
$$I(\lambda) = I_{base} + I_{contrast} \cdot V \cdot \cos\left(\frac{4\pi n t}{\lambda} + \phi_0\right)$$
Where:
- $n$: Refractive index of the medium (usually 1.0 for air).
- $V$: Visibility (coherence) factor.
- $\phi_0$: Phase shift upon reflection (typically $\pi$).

### 1.2 Spectral Integration
For broadband light (e.g., white light), the engine performs spectral integration over a range of wavelengths weighted by the Spectral Power Distribution (SPD) $S(\lambda)$ and the camera's Quantum Efficiency (QE) $Q(\lambda)$:
$$I_{channel} = \int S(\lambda) \cdot Q_{channel}(\lambda) \cdot I(\lambda) \, d\lambda$$
The simulator uses a chunked trapezoidal integration method for high accuracy.

---

## 2. Multi-Layer Simulation Pipeline

The engine follows a three-layer complexity model to facilitate progressive benchmarking.

### Layer 0: Ideal Physics
- **Pure Interference**: Generates the raw interference pattern based on the mathematical model.
- **Floating Point Precision**: Outputs linear intensity maps without noise or quantization.

### Layer 1: Optical System (Optics)
- **Illumination Modeling**: Adds non-uniform illumination using vignetting and linear gradients.
- **Point Spread Function (PSF)**: Simulates optical blur using Gaussian or Airy disk models.
- **Geometric Constraints**: Ensures the rings are within the Field of View (FOV) and meet physical measurability criteria.

### Layer 2: Imaging Chain (Sensor & ISP)
- **Sensor Physics**:
    - **Poisson-Gaussian Noise**: Models shot noise and read noise.
    - **Bayer Mosaicing**: Simulates the Color Filter Array (CFA).
    - **Quantization & Saturation**: Models full-well capacity and bit-depth (8/16-bit).
- **ISP Pipeline**:
    - **Demosaicing**: Bilinear or high-quality interpolation.
    - **Color Transformation**: Application of Camera Matrix and White Balance.
    - **Gamma Correction**: Mapping linear RAW values to sRGB space.
- **Environmental Factors**: Adds random occlusions (dust, scratches) to simulate real-world conditions.

---

## 3. Software Architecture

The simulation engine is built using **PyTorch**, providing several key advantages:

### 3.1 Modular Design
- `core/`: Low-level physical kernels (spectral integration, grid generation).
- `rendering/`: High-level logic for sampling parameters and managing the rendering flow.
- `noise_model_torch.py`: Vectorized noise generation.
- `isp_torch.py`: Differentiable Image Signal Processing.

### 3.2 Performance & Scalability
- **GPU Acceleration**: All heavy lifting (spectral integration, PSF convolution, noise) is performed on the GPU.
- **Batch Processing**: Supports simultaneous generation of hundreds of samples.
- **JIT Compilation**: Critical kernels are optimized using `torch.compile` to reduce Python overhead.

### 3.3 Differentiability
The majority of the pipeline is implemented using differentiable PyTorch operations, enabling its use in:
- Physics-Informed Neural Networks (PINNs).
- Gradient-based parameter estimation (Inverse Rendering).

---

## 4. Usage Guide

### 4.1 Dataset Generation (CLI)
Use the provided script to generate datasets with complex configurations:
```bash
python generate_dataset_torch.py --config configs/benchmark_v3.yaml --output out/my_dataset
```

### 4.2 Programmatic API
You can use the simulator directly in your Python code:
```python
from newton_rings_torch import NewtonRingsSimulatorTorch, ImageSpec

# Initialize simulator
spec = ImageSpec(height=512, width=512, pixel_size_m=3.45e-6)
sim = NewtonRingsSimulatorTorch(spec, device="cuda")

# Define parameters
params = {
    "curvature_radius_m": 1.5,
    "wavelength_m": 550e-9,
    "camera_mode": "rgb"
}

# Render
img, maps = sim.render(params, layer="L2")
```

---

## 5. Directory Structure
```text
src/newton_rings_torch/
├── core/                  # Physical & Mathematical Kernels
├── rendering/             # Rendering Logic & Parameter Sampling
├── camera_profiles.py     # Spectral Response Data
├── noise_model_torch.py   # Sensor Noise Simulation
├── isp_torch.py           # Image Signal Processor
└── dataset_generator_torch.py # Batch Generation Utilities
```
