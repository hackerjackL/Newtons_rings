# 牛顿环项目详细缺陷诊断报告 (Detailed Defect Report)

尽管您提到当前数据“还算OK”，但基于 Top-Tier (CVPR/TPAMI/Nature Photonics) 的标准，目前的物理建模和数据生成流程中存在**3个隐蔽但致命的缺陷**。这些缺陷不会导致程序崩溃，但会使生成的图像在物理专家眼中显得“一眼假”，从而严重削弱论文的说服力。

## 1. 物理光学建模缺陷 (Physics & Optics Flaws)
### 1.1 错误的 Airy Disk 实现 (致命)
*   **代码位置**: `src/newton_rings_torch/core/psf_torch.py` (L25-44)
*   **问题**: 目前的 `airy_kernel` 实现是一个**高斯近似** (`torch.exp(-(xx**2 + yy**2) / (2.0 * sigma_approx**2))`)。
*   **物理事实**: 真实的 Airy Disk 具有显著的**旁瓣 (Side Lobes)** 衍射环。高斯近似完全丢弃了这些旁瓣。对于精密光学测量，这些衍射环是限制分辨率的关键物理特征。
*   **后果**: 生成的图像缺乏真实光学系统特有的“振铃效应”，导致训练出的去模糊 (Deblurring) 模型在真实数据上失效。

### 1.2 泊松噪声模型偏差 (隐蔽)
*   **代码位置**: `src/newton_rings_torch/noise_model_torch.py` (L47)
*   **问题**: `shot = torch.poisson(lam) / ppp`。
*   **物理事实**: 泊松分布 `Poisson(lam)` 的方差是 `lam`。归一化后的方差变为 `lam / ppp^2`。在低光照下（`lam` 小），泊松噪声不再近似于高斯噪声，且具有显著的**信号依赖性 (Signal Dependency)**。代码中简单的除法可能在极低光照区域引入数值偏差。
*   **建议**: 应直接在电子数 (Electrons) 域进行所有噪声叠加，最后再进行增益转换和量化，严格遵循 `Photons -> Electrons -> DN` 的物理过程。

### 1.3 缺乏动态范围压缩 (DRC)
*   **代码位置**: `configs/vis512_final_benchmark.yaml`
*   **问题**: 配置中 `isp_auto_exposure: true` 仅做简单的线性增益。
*   **物理事实**: 工业相机通常会启用 Gamma 校正或 Log 压缩来保留高光细节。牛顿环中心通常极亮（或极暗），简单的线性增益容易导致**中心过曝饱和**，丢失最关键的接触点信息。

## 2. 数据分布缺陷 (Data Distribution Flaws)
### 2.1 "完美"的对准假设
*   **代码位置**: `configs/vis512_final_benchmark.yaml`
*   **问题**: `tilt_x/y` 范围仅为 `±0.00005` (50 µrad)。
*   **现实**: 在实际工业检测中，透镜倾斜往往达到 `1-2度` (约 0.02 rad)。目前的倾斜范围过小，导致生成的图像几乎都是完美的同心圆。
*   **后果**: 模型无法学会处理“椭圆化”或“偏心”的牛顿环，泛化能力极差。

### 2.2 缺乏彩色边缘伪影 (CA)
*   **问题**: 即使在 RGB 模式下，三个通道的 PSF 大小似乎是一样的 (`sigma` 参数共享)。
*   **现实**: 真实透镜存在**色差 (Chromatic Aberration)**，蓝光的焦距短，红光的焦距长。这意味着不同颜色通道的模糊程度 (PSF Sigma) 应该不同。
*   **后果**: 图像边缘缺乏真实的“紫边”或“绿边”效应，这在精密测量中是必须校正的误差源。

## 3. 改进建议 (Action Plan)
1.  **修复 Airy Kernel**: 使用 `scipy.special.j1` 预计算真实的贝塞尔函数核，而非高斯近似。
2.  **扩大参数域**: 将 YAML 中的 `tilt` 范围扩大 100 倍，`blur_sigma` 范围扩大 2 倍。
3.  **引入色差**: 在 `simulator_torch.py` 中，根据波长动态调整 `blur_sigma` ($ \sigma(\lambda) \propto |1/\lambda - 1/\lambda_0| $)。

这些修改不需要重写整个架构，只需微调核心物理函数和配置文件，即可显著提升数据的“顶刊级”真实感。
