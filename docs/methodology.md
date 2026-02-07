# Algorithm Methodologies

The **Newtons_rings** benchmark evaluates three distinct classes of algorithms: **Phase-Based Physical Priors**, **Feature-Invariant Regression**, and **Multi-Task Physics-Informed Learning**.

---

## 1. Phase-Based Physical Priors (Classical)

Traditional training-free methods rely on extracting the phase information from the fringe pattern to calculate the curvature radius $R$.

### 1.1 Fourier Transform Profilometry (FTP)
FTP transforms the spatial signal into the frequency domain to isolate the fundamental fringe frequency. The carrier frequency $f_0$ is related to the curvature radius through the radial phase gradient:

$$ \frac{d\phi}{dr} = \frac{4\pi n r}{\lambda R} $$

### 1.2 Wavelet and Phase Shifting
*   **Wavelet Transform**: Provides localized frequency analysis, particularly useful for handling non-stationary fringe frequencies in Newton's rings.
*   **Phase Extraction**: Algorithms like the Hilbert Transform are used to reconstruct the analytical signal and extract the wrapped phase map.

---

## 2. Feature-Invariant Regression (ML)

Machine Learning baselines utilize handcrafted feature extractors combined with non-linear regressors (e.g., Random Forest, XGBoost).

### 2.1 Feature Engineering
The suite extracts multi-scale visual features:
*   **Geometric Invariance**: **Polar Unwarping** transforms concentric fringes into a 1D radial profile, followed by FFT frequency analysis.
*   **Texture Descriptors**: **HOG** (Histogram of Oriented Gradients) and **LBP** (Local Binary Patterns) capture the structural and textural signatures of the interference rings.

### 2.2 Separate Feature Scaling
To prevent low-dimensional physical priors (e.g., $\lambda$, $n$) from being overshadowed by high-dimensional image features, we implement **Separate Feature Scaling**:

$$ X_{scaled} = \left[ \text{Scaler}_{img}(X_{img}) \oplus \text{Scaler}_{phys}(X_{phys}) \right] $$

This ensures that the regressor maintains sensitivity to the underlying physics while processing complex visual descriptors.

---

## 3. Multi-Task Physics-Informed Learning (DL)

Deep Learning baselines leverage end-to-end convolutional and transformer architectures (e.g., ResNet, ViT, Swin) with two key academic-grade enhancements.

### 3.1 Multi-Task Learning (MTL) for Feature Quality
To force the backbone to extract physics-relevant visual features (rather than memorizing the training distribution), we implement an auxiliary **Wavelength Reconstruction** task:

$$ \mathcal{L}_{total} = \mathcal{L}_{radius}(R, \hat{R}) + \alpha \cdot \mathcal{L}_{wavelength}(\lambda, \hat{\lambda}) $$

By requiring the model to reconstruct the illumination wavelength from the image alone, the backbone is incentivized to learn the relationship between fringe spacing and phase.

### 3.2 Feature-Level Fusion and Physics Dropout
Physical priors ($\lambda$, $n$) are fused with visual features after the Global Average Pooling (GAP) layer. To prevent the model from over-relying on the provided physics, we introduce **Physics Dropout**. During training, the physics vector $p_{vec}$ is randomly masked with a probability $P_{drop}$ (typically 0.2):

$$ \hat{p}_{vec} = p_{vec} \cdot \text{Bernoulli}(1 - P_{drop}) $$

### 3.3 Multi-Level Curriculum Training
To enhance generalization across varying noise and geometric conditions, the framework supports **Multi-Dataset Concatenation**. By training on the union of Easy, Medium, and Hard datasets, the model learns a broader spectrum of physical perturbations:

$$ \mathcal{D}_{train} = \mathcal{D}_{easy} \cup \mathcal{D}_{medium} \cup \mathcal{D}_{hard} $$

This approach ensures that the model maintains high precision in ideal conditions while developing the robustness required for extreme industrial scenarios.
