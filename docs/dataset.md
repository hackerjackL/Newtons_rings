# Domain-Randomized Synthetic Dataset Methodology

The **Newtons_rings** benchmark utilizes a domain-randomized simulation strategy to generate diverse and challenging datasets. This methodology ensures that algorithms are evaluated not only on ideal physical models but also on their robustness to realistic perturbations and cross-domain shifts.

---

## 1. Domain-Randomized Sampling

Datasets are constructed by sampling physical and system parameters from predefined distributions. This approach simulates various experimental setups, ranging from high-precision laboratory measurements to low-cost industrial inspections.

### 1.1 Parameter Distributions
The simulator uses a configuration-driven sampling engine (see `configs/*.yaml`). Key parameters and their typical distributions include:
*   **Curvature Radius ($R$)**: Uniformly sampled within $[R_{min}, R_{max}]$ (e.g., 0.2m to 1.0m).
*   **Wavelength ($\lambda$)**: Sampled to represent specific light sources (Narrowband LEDs vs. Broadband White Light).
*   **System Perturbations**: Gaussian-sampled center offsets ($\Delta x, \Delta y$), lens tilt ($\theta_x, \theta_y$), and vignetting strength.

### 1.2 Benchmark Difficulty Levels
The benchmark defines three hierarchical levels of complexity:

| Level | Perturbation Type | Description |
| :--- | :--- | :--- |
| **Easy** | Near-Ideal | Minor center offsets (±10px), high SNR, perfect alignment. |
| **Medium** | Geometric Shift | Moderate offsets (±35px), introducing translation variance. |
| **Hard** | Combined Noise | Large offsets (±50px), high noise (30e-), and 35% random occlusion. |

---

## 2. Multi-Domain Architecture

To test generalization, the simulator supports generating data across multiple "domains," each representing a distinct hardware configuration:

1.  **Precision Mono**: Simulates a high-end monochrome sensor with a 589nm Sodium light source. Used as the reference "physics-pure" domain.
2.  **Scientific Red/Blue**: Simulates narrowband LED illumination with typical laboratory CMOS sensors.
3.  **Industrial Sodium**: Focuses on monochromatic industrial inspection scenarios.
4.  **Cheap Microscope**: A challenging domain with high read noise, broadband white light, significant chromatic aberration, and lens vignetting.

---

## 3. Data Structure and Ground Truth

### 3.1 Directory Organization
```text
benchmark_[level]/
├── images_raw/           # 16-bit linear mosaic or grayscale images
├── images_srgb/          # 8-bit gamma-corrected sRGB images
├── labels/               # Ground truth metadata
│   └── [split].jsonl     # Training/Validation/Testing labels
└── manifest.json         # Global metadata (normalization ranges, splits)
```

### 3.2 Labeling and Normalization
Each sample is accompanied by a rich metadata entry in `.jsonl` format, providing the exact physical parameters used for generation. For regression tasks, target variables (e.g., $R$) are normalized based on the `target_range` defined in the `manifest.json`:

$$ R_{norm} = \frac{R - R_{min}}{R_{max} - R_{min}} $$

This ensures numerical stability across different architectures and optimizes the convergence of gradient-based optimizers.
