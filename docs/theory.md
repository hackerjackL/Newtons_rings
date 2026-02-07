# Forward Physical Imaging Model

The **Newtons_rings** simulator implements a comprehensive forward physical imaging model that characterizes the transition from wave-optics interference to digital image formation. The methodology is structured into three fundamental stages: **Interference Physics**, **Optical Propagation**, and **Digital Acquisition**.

---

## 1. Wave Interference Physics

The core signal is generated based on the interference of polychromatic light within the air gap formed between a planoconvex lens and a flat glass plate.

### 1.1 Optical Path Difference (OPD)
For a lens with a curvature radius $R$ (the target variable), the thickness of the air gap $t(r)$ at a radial distance $r$ from the contact point is defined by the paraxial approximation:

$$ t(r, \theta) = t_0 + \frac{r^2}{2R} + \text{tilt}(r, \theta) $$

where $t_0$ is the minimum gap thickness and the tilt term accounts for off-axis alignment. In cases of astigmatism, $R$ is decomposed into orthogonal components $R_x$ and $R_y$.

### 1.2 Interference Intensity
The local intensity $I$ for a specific wavelength $\lambda$ is governed by the two-beam interference equation:

$$ I(r, \lambda) = I_{base} + I_{contrast} \cdot \left[ 1 + V \cdot \cos\left( \frac{4\pi n t(r)}{\lambda} + \phi_0 \right) \right] $$

*   **$V$ (Visibility)**: Represents the fringe contrast, modulated by the temporal coherence of the light source.
*   **$\phi_0$**: The phase shift (half-wave loss) occurring at the air-glass interface.
*   **$n$**: The refractive index of the medium (air).

### 1.3 Polychromatic Spectral Integration
To simulate realistic light sources (e.g., LEDs, Halogen), the simulator performs integration over the Spectral Power Distribution (SPD) $S(\lambda)$ and the sensor's spectral sensitivity $Q(\lambda)$:

$$ I_{total}(r) = \int_{\Lambda} S(\lambda) \cdot I(r, \lambda) \cdot Q(\lambda) \cdot e^{-\left(\frac{\Delta L}{\ell_c}\right)^2} \, d\lambda $$

The exponential term models the coherence decay as the OPD increases relative to the coherence length $\ell_c$. This integration is implemented via high-precision numerical summation over discrete wavelength samples.

---

## 2. Optical Propagation and Aberrations

The ideal interference pattern is further modulated by the characteristics of the imaging system.

### 2.1 Point Spread Function (PSF) Modulation
Defocus, diffraction limits, and optical scattering are modeled by convolving the ideal intensity with a spatially-invariant PSF:

$$ I_{optical} = I_{total} * \text{PSF}(\sigma_{blur}) $$

The simulator supports **Gaussian** kernels for general blur and **Airy Disk** models for diffraction-limited systems.

### 2.2 Chromatic Aberration (CA)
Wavelength-dependent defocus is modeled by scaling the PSF width $\sigma$ based on the deviation from the reference wavelength (typically 550nm):

$$ \sigma(\lambda) = \sigma_0 \cdot (1 + \kappa_{CA} \cdot \frac{|\lambda - \lambda_{ref}|}{\lambda_{ref}}) $$

### 2.3 Illumination Non-uniformity
Vignetting and gradient illumination are applied to simulate non-ideal light field distributions:

$$ I_{field}(x, y) = I_{optical}(x, y) \cdot \mathcal{A}(x, y) $$

where $\mathcal{A}$ accounts for radial fall-off and linear gradients.

---

## 3. Digital Acquisition and Noise Modeling

The final stage simulates the conversion of the optical signal into digital units (DN) through a camera sensor and Image Signal Processor (ISP).

### 3.1 Sensor Physics
The conversion follows a Poisson-Gaussian noise model:

$$ \text{DN}(x, y) = \text{Quantize} \left( \frac{\text{Poisson}(\Phi \cdot I_{field}) + \mathcal{N}(0, \sigma_{read}^2)}{\text{Gain}} + \text{BlackLevel} \right) $$

*   **$\Phi$**: Photons per pixel, representing the exposure level.
*   **$\sigma_{read}$**: Sensor read noise.
*   **Quantize**: Analog-to-Digital Conversion (ADC) simulated at various bit depths (e.g., 12-bit).

### 3.2 ISP Pipeline
For sRGB output, the raw signal undergoes:
1.  **Demosaicing**: Reconstruction of full color from Bayer mosaic.
2.  **Color Space Mapping**: Application of Color Correction Matrices (CCM).
3.  **Tone Mapping**: Gamma correction ($\gamma = 2.2$) and dynamic range compression.
4.  **Occlusion**: Random structural masking (35% probability in Hard level) to simulate dust or physical obstructions.
