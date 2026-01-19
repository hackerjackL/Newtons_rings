# Physical Theory and Simulation Model

This document details the physics-based simulation engine used in **Newtons_rings**. The simulator implements a **Three-Layer Complexity Model (L0-L2)** to generate high-fidelity synthetic data, covering the entire pipeline from physical interference to digital sensor formation.

## Overview: The L0-L2 Model

The simulation is divided into three distinct layers, each handling a specific stage of the imaging process:

| Layer | Name | Responsibility | Key Physics |
| :--- | :--- | :--- | :--- |
| **L0** | **Physics Layer** | Ideal interference pattern generation | Wave optics, OPD, Phase, Spectrum |
| **L1** | **Optics Layer** | Optical system effects | PSF Blur, Vignetting, Aberrations |
| **L2** | **Sensor Layer** | Digital image formation | Shot Noise, Read Noise, Bayer CFA, ISP |

---

## L0: Physics Layer (Interference)

The core of the simulation is the generation of Newton's rings interference patterns based on wave optics.

### 1. Optical Path Difference (OPD)
For a planoconvex lens of radius $R$ placed on a flat surface, the air gap thickness $t(r)$ at a radial distance $r$ is approximated by:

$$ t(r) \approx \frac{r^2}{2R} $$

The optical path difference (OPD) between the reflected rays from the curved lens surface and the flat glass plate is:

$$ \Delta = 2 n t(r) + \frac{\lambda}{2} $$

where:
*   $n$: Refractive index of the medium (air gap).
*   $\lambda/2$: Phase shift due to reflection at the air-glass interface (hard/soft boundary).

### 2. Interference Intensity
The intensity $I(r, \lambda)$ for a specific wavelength $\lambda$ is given by the two-beam interference equation:

$$ I(r, \lambda) = I_0 \left[ 1 + V \cos\left( \frac{4\pi n t(r)}{\lambda} + \pi \right) \right] $$

*   $V$: Visibility (fringe contrast), affected by coherence and surface reflectivity.
*   $\pi$: The phase shift term.

### 3. Broadband Integration (Polychromatic Light)
For broadband light sources (e.g., White LED, Halogen), the simulator integrates intensity across the visible spectrum (approx. 400nm - 700nm):

$$ I_{total}(r) = \int S(\lambda) \cdot I(r, \lambda) \cdot C(\lambda) \, d\lambda $$

*   $S(\lambda)$: Spectral power distribution (SPD) of the light source.
*   $C(\lambda)$: Camera spectral sensitivity function (Quantum Efficiency).

**Implementation Note:**
This integration is numerically approximated using `torch.sum` over discrete wavelength channels (typically 3-31 samples depending on configuration).

---

## L1: Optics Layer (Imaging System)

This layer simulates the imperfections of the optical system before the light hits the sensor.

### 1. Point Spread Function (PSF)
The ideal intensity map is convolved with a PSF to simulate defocus and diffraction limits:

$$ I_{blurred} = I_{ideal} * \text{PSF} $$

Supported PSF models:
*   **Gaussian**: Standard approximation for general defocus.
*   **Airy Disk**: Physically accurate diffraction model (future support).

### 2. Vignetting
Light fall-off towards the edges of the image is modeled using a $\cos^4(\theta)$ approximation or radial polynomial falloff:

$$ I_{vignetted}(x, y) = I_{blurred}(x, y) \cdot M_{vig}(x, y) $$

### 3. Geometry & Aberrations
*   **Astigmatism**: Modeled by allowing different curvature radii $R_x, R_y$ along orthogonal axes.
*   **Tilt**: Simulates the lens being slightly off-axis, transforming circular rings into ellipses or shifting the center.

---

## L2: Sensor Layer (Digital Formation)

This layer converts the continuous optical signal into discrete digital numbers (DN), modeling the camera sensor electronics.

### 1. Photon Shot Noise (Poisson)
The arrival of photons is a quantum process modeled by Poisson statistics. The signal is scaled to photon counts before noise addition:

$$ N_{photons} \sim \text{Poisson}(I_{optical} \cdot t_{exp} \cdot \text{Gain}) $$

### 2. Read Noise (Gaussian)
Electronic noise from the sensor readout circuitry is added:

$$ N_{read} \sim \mathcal{N}(0, \sigma_{read}^2) $$

### 3. Bayer CFA & Demosaicing
*   **Mosaic**: The sensor captures only one color channel per pixel (R, G, G, B pattern).
*   **Demosaicing**: A bilinear or high-quality interpolation algorithm reconstructs the full RGB image.

### 4. Image Signal Processor (ISP)
The raw sensor data undergoes a pipeline to produce the final sRGB image:
*   **White Balance**: Gains applied to R and B channels.
*   **Color Correction Matrix (CCM)**: Maps sensor RGB to sRGB color space.
*   **Gamma Correction**: Non-linear tone mapping (typically $\gamma=2.2$).
*   **Quantization**: Rounding to 8-bit integers (0-255).

---

## Physical Constraints & Assumptions

1.  **Paraxial Approximation**: The simulator assumes small angles (paraxial region), valid for typical Newton's rings setups.
2.  **No Multiple Reflections**: Only the primary interference (two-beam) is modeled; Fabry-Perot effects are neglected (valid for low-reflectivity surfaces).
3.  **Dispersion**: Currently, refractive index $n$ is treated as constant across wavelengths in the standard model (can be extended).
