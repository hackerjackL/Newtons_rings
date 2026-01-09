# 牛顿环基准（NewtonRingsBench）物理模型与Benchmark协议：公式全集与实现映射（中文深度版）

本文档面向项目内部研究使用，目标是把本仓库“已经实现”的物理—成像闭环前向模型、数据标注、可观测性分层与评测协议，用**可复查的数学公式**完整展开，并逐条映射到代码实现位置，形成可作为论文工作基石的“工程级理论说明”。本文档不是论文；它强调的是“可操作、可复现、可审计”的理解框架与设计取舍。

**范围声明（非常重要）**
- 本文档只覆盖仓库中当前实现（Torch backend）对应的数学/物理模型与评测协议。所有公式均以实际代码为准。
- 某些环节采用了工程近似（例如 Airy PSF 的高斯近似、JPEG 回环的 CPU 逐样本实现等），本文会明确标注近似及其在代码中的表现。
- 文中“L0/L1/L2”指的是生成数据时的复杂度层级；“RAW/sRGB/Sequence”指观测轨道（track）。

---

## 0. 记号、单位与坐标约定

### 0.1 基本记号
- 图像尺寸：高 \(H\)、宽 \(W\)（单位：像素）
- 像素物理尺寸：\(p\)（单位：m/pixel），对应 `pixel_size_m`
- 像素坐标：\((u,v)\)（单位：pixel），其中
  - \(u\in[0,W-1]\)，\(v\in[0,H-1]\)
  - 代码里以 `xx, yy` 表示网格，均为从 0 开始的像素索引
- 环纹中心：
  - 图像几何中心：\(\big(\frac{W-1}{2},\frac{H-1}{2}\big)\)
  - 采样偏移：`center_dx_px, center_dy_px`
  - 绝对中心：
    \[
    x_0=\frac{W-1}{2}+\Delta x,\quad y_0=\frac{H-1}{2}+\Delta y
    \]
    其中 \(\Delta x=\texttt{center\_dx\_px}\)、\(\Delta y=\texttt{center\_dy\_px}\)  
    实现：`benchmark/evaluate.py` 中 GT 解析（`x0=(w-1)/2+dx`），见 [evaluate.py](file:///root/autodl-tmp/Newtons_rings/benchmark/evaluate.py#L108-L116)。
- 物理平面坐标（以中心为原点）：
  \[
  x=(u-x_0)p,\quad y=(v-y_0)p
  \]
  实现：`make_grid`（`dx_m=(xx-cx)*pixel_size_m`），见 [imaging_utils_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/imaging_utils_torch.py#L9-L36)。

### 0.2 物理参数
- 折射率：\(n\)（无量纲），对应 `refractive_index`
- 曲率半径：\(R\)（m），对应 `curvature_radius_m`
  - 支持散光（椭圆等效）：\(R_x, R_y\)（m），对应 `curvature_radius_x_m, curvature_radius_y_m`
- 最小气隙厚度：\(t_0\)（m），对应 `t0_m`
- 倾斜项：\(\alpha_x,\alpha_y\)（无量纲/近似为 rad），对应 `tilt_x, tilt_y`
  - 代码中以线性厚度项 \( \alpha_x x + \alpha_y y \) 形式加入（更精确的几何意义可视作小角度近似下的楔形项）
- 相位偏置：\(\phi_0\)（rad），对应 `phase_offset_rad`
- 可见度（非相干因素总括）：\(V\in[0,1]\)，对应 `visibility`
- 参考波长：\(\lambda\)（m），对应 `wavelength_m`
  - 对宽谱/族谱（family/SPD）情形，`wavelength_m` 作为“记录用中心/参考波长”，而实际渲染会使用离散谱网格 \(\{\lambda_k\}\) 与权重 \(\{w_k\}\)

---

## 1. 薄膜干涉前向模型（L0 核心）

本仓库的核心渲染在“反射干涉”框架下构建：光在两界面反射形成光程差（OPD），最终强度由相位差的余弦项决定。工程实现上以“厚度场 \(t(x,y)\)”为中介，构建相位系数再除以波长形成相位。

### 1.1 气隙厚度场 \(t(x,y)\)：球面+散光+倾斜

#### 1.1.1 代码实现的厚度模型
在 Torch simulator 中厚度写成：
\[
t(x,y)=t_0+\frac{x^2}{2R_x}+\frac{y^2}{2R_y}+\alpha_x x+\alpha_y y
\]
其中 \(x,y\) 为以中心为原点的物理坐标（单位：m）。

实现位置：`NewtonRingsSimulatorTorch.render` 与 `render_tracks` 内部（`t = t0 + dx^2/(2Rx) + dy^2/(2Ry) + tilt_x*dx + tilt_y*dy`），见 [simulator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/simulator_torch.py#L96-L101)。

#### 1.1.2 各向同性（无散光）退化
当 \(R_x=R_y=R\) 时：
\[
t(x,y)=t_0+\frac{x^2+y^2}{2R}+\alpha_x x+\alpha_y y
\]

### 1.2 相位与光程差：`phase_coeff`、\(\phi\)、OPD

#### 1.2.1 相位构造的工程写法
代码中先定义
\[
\texttt{phase\_coeff}(x,y)=4\pi n\,t(x,y)
\]
随后对每个波长形成相位
\[
\phi(x,y;\lambda)=\frac{\texttt{phase\_coeff}(x,y)}{\lambda}+\phi_0
\]
实现：`phase_coeff=(4*pi*n)*t`，`phi = phase_coeff / wavelength + phi0`，见 [simulator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/simulator_torch.py#L100-L103) 与 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L100-L117)。

#### 1.2.2 OPD（光程差）在代码中的定义
在相干衰减部分，代码使用
\[
\mathrm{OPD}(x,y)=\frac{|\texttt{phase\_coeff}(x,y)|}{2\pi}=2n|t(x,y)|
\]
实现：`opd_m = abs(phase_coeff)/(2*pi)`，见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L94-L97)。

备注：
- 这里对 OPD 取绝对值，是一种稳定的工程选择（在反射几何下 \(t\ge 0\) 时等价）。
- 该 OPD 定义与“反射干涉的往返路径 \(2nt\)”一致。

### 1.3 宽谱/族谱的离散光谱表示：\(\{\lambda_k,w_k\}\)

渲染时把连续谱积分近似为离散加权和。对光谱网格：
\[
\lambda_k\in[\lambda_{\min},\lambda_{\max}],\quad w_k\ge 0,\quad \sum_{k=1}^{N} w_k=1
\]

#### 1.3.1 光源 SPD 的实现（Torch）
光谱网格与权重由 `build_spd` 构建，支持：
- 单色（monochrome）：\(N=1\)
- 窄带（narrowband）：\(N=1\)
- 白光近似（white）：高斯谱
  \[
w(\lambda)\propto \exp\Big(-\frac{(\lambda-\lambda_c)^2}{2\sigma_\lambda^2}\Big),\quad \sigma_\lambda=\mathrm{FWHM}/(2\sqrt{2\ln 2})
  \]
- 模板谱（template/spd）：内置模板（单峰/多峰/卤素暖光近似）或 CSV 插值
- 语义族谱（family）：高斯/洛伦兹/多峰混合（用于可诊断 OOD）

实现：`light_sources_torch.build_spd`，见 [light_sources_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/light_sources_torch.py#L20-L122)。

### 1.4 相干长度与相干衰减（部分相干建模）

该仓库显式引入“带宽导致的条纹洗出（wash-out）”机制。核心思想是：谱越宽，相干长度越短，同一 OPD 下可见度越低。

#### 1.4.1 有效中心波长与谱方差
在离散权重 \(w_k\) 下：
\[
\bar{\lambda}=\sum_k w_k\lambda_k,\quad
\sigma_\lambda^2=\sum_k w_k(\lambda_k-\bar{\lambda})^2
\]
实现：`compute_coherence_length`，见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L5-L38)。

#### 1.4.2 代码中相干长度定义
代码采用：
\[
L_c=\frac{\bar{\lambda}^2}{2\pi\sigma_\lambda}
\]
实现：`Lc = lam_mean^2/(2*pi*sigma_lambda)`，见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L22-L29)。

并给出一个“等效 FWHM”的记录量：
\[
\mathrm{FWHM}_{\mathrm{eff}}=2.35482\,\sigma_\lambda
\]
实现同上，见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L31-L37)。

#### 1.4.3 相干衰减函数 \(\gamma(\mathrm{OPD})\)
默认“高斯衰减”（工程上可视为光谱高斯时的合理近似）：
\[
\gamma(\mathrm{OPD})=\exp\Big(-\frac{1}{2}\big(\frac{\mathrm{OPD}}{L_c}\big)^2\Big)
\]
实现：`gamma = exp(-0.5*(opd/Lc)^2)`，见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L41-L62)。

可选“指数/洛伦兹形式”（代码里名为 lorentzian/cauchy，但具体实现为指数衰减）：
\[
\gamma(\mathrm{OPD})=\exp\Big(-\frac{|\mathrm{OPD}|}{L_c}\Big)
\]
实现：`gamma = exp(-abs(opd)/Lc)`，见同文件 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L55-L57)。

数值稳定处理：
- 当 \(L_c>10^6\) 或 \(L_c\le 0\) 时，直接置 \(\gamma=1\)（相当于近似完全相干）
  实现：见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L58-L61)。

### 1.5 灰度强度：离散谱加权余弦和 + 相干衰减

#### 1.5.1 归一化权重
灰度权重先归一化：
\[
\tilde{w}_k=\frac{w_k}{\sum_j w_j}
\]
实现：`w = w / sum(w)`，见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L88-L90)。

#### 1.5.2 光谱余弦和
定义：
\[
C(x,y)=\sum_{k=1}^{N}\tilde{w}_k\cos\Big(\frac{4\pi n t(x,y)}{\lambda_k}+\phi_0\Big)
\]
实现：构造 `phi = phase_coeff/wl + phi0`，再 `cos(phi)*w` 后对谱维求和，见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L100-L116)。

#### 1.5.3 DC 项与对比度/可见度缩放（代码的精确形式）
代码把强度写成：
\[
I(x,y)=I_{\mathrm{dc}}+\frac{c}{2}\,V\,\gamma(x,y)\,C(x,y)
\]
其中
\[
I_{\mathrm{dc}}=b+\frac{c}{2}
\]
`b` 为 `base`（`intensity_base`），`c` 为 `contrast`（`intensity_contrast`）。

实现：`I_dc = base + con*0.5`，`I = I_dc + con*0.5*vis*gamma*cos_sum`，随后 clamp 到 \([0,1]\)，见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L98-L121)。

解释（与工程实现一致）：
- 若 \(C(x,y)\in[-1,1]\)，且 \(V\gamma\in[0,1]\)，则 \(I\) 在
  \[
  \Big[b+\frac{c}{2}-\frac{c}{2}V\gamma,\;\; b+\frac{c}{2}+\frac{c}{2}V\gamma\Big]
  \]
  范围变化。该形式更像“以 \(b+\frac{c}{2}\) 为中心”的对比度摆动，而非经典教科书里 \(b+c\cos(\cdot)\) 的直接写法；两者可通过重参数映射互相等价。

### 1.6 RGB 强度：SPD × 相机光谱响应的离散融合

RGB 渲染在本仓库里是“谱维积分 + 三通道响应加权”的组合。核心思想：
- 光源决定谱权重 \(w_k\)
- 相机 QE 曲线决定每个波长对 R/G/B 的贡献 \(Q_c(\lambda_k)\)

#### 1.6.1 相机 QE 曲线（内置高斯族）
对波长（nm）：
\[
Q_c(\lambda)\propto a_c\exp\Big(-\frac{(\lambda-\mu_c)^2}{2\sigma_c^2}\Big)
\]
并根据校准模式进行归一化：
- `per_channel_norm`：每通道独立归一化到 \([0,1]\)
- `absolute/relative_shape`：全局按最大值归一化，尽量保持通道间幅度比例

实现：`camera_profiles.get_camera_rgb_response` 与 `_calibrate_response`，见 [camera_profiles.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/camera_profiles.py#L37-L170)。

#### 1.6.2 RGB 的谱权重构造（实现语义）
在 simulator 的 `render_tracks` 分支中：
- 先用 `build_spd` 得到 \(\{\lambda_k, w_k\}\)
- 再用 `build_camera_response` 得到 \(Q_c(\lambda_k)\)
- 构造“原始权重”
  \[
  w^{(c)}_k = Q_c(\lambda_k)\,w_k
  \]
实现：`w_raw = Q * w_s`，见 [simulator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/simulator_torch.py#L255-L282)。

#### 1.6.3 RGB 干涉积分（代码的精确结构）
`broadband_interference_rgb` 的实现做了两层归一化与能量校正：

1) 计算“全通道总权重”并用于相干长度估计：
\[
w^{(\mathrm{tot})}_k=\sum_{c\in\{r,g,b\}} w^{(c)}_k,\quad \tilde{w}^{(\mathrm{tot})}_k=\frac{w^{(\mathrm{tot})}_k}{\sum_j w^{(\mathrm{tot})}_j}
\]
用于 \(\bar{\lambda},\sigma_\lambda,L_c\) 与 \(\gamma(\mathrm{OPD})\)。

2) 对每个通道独立归一化后计算余弦和：
\[
\tilde{w}^{(c)}_k=\frac{w^{(c)}_k}{\sum_j w^{(c)}_j},\quad
C_c(x,y)=\sum_k \tilde{w}^{(c)}_k\cos\Big(\frac{4\pi nt}{\lambda_k}+\phi_0\Big)
\]

3) 使用与灰度一致的 DC+缩放形式：
\[
I_c(x,y)=\Big(b+\frac{c}{2}\Big)+\Big(\frac{c}{2}V\gamma(x,y)\Big)\,C_c(x,y)
\]

4) 通道能量比例（`g_r,g_g,g_b`）与全局归一化（`g_max`）：
代码将
\[
g_c=\frac{\sum_k w^{(c)}_k}{\sum_k w^{(\mathrm{tot})}_k}
\]
并对整体除以 \(\max_c \sum_k w^{(c)}_k\) 进行归一化，以避免由于权重规模导致的溢出/过曝。

实现：见 [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py#L160-L266)（该函数还采用按谱维 chunk 的方式避免巨大张量）。

---

## 2. L1：光学系统（照明非均匀 + PSF）

L1 旨在把“纯物理干涉图”推向更接近真实成像的观测：加入照明场、像差/衍射导致的模糊等。

### 2.1 照明模型：线性梯度 + 径向项 + 暗角

对归一化坐标：
\[
x_n=\frac{2u}{W-1}-1,\quad y_n=\frac{2v}{H-1}-1,\quad r^2=x_n^2+y_n^2
\]

定义梯度项：
\[
G(u,v)=1+g_x x_n+g_y y_n+g_r r^2
\]
并 clamp 到 \([0.2,2.5]\)：
\[
\tilde{G}=\mathrm{clip}(G,0.2,2.5)
\]

暗角项：
\[
V(u,v)=\mathrm{clip}(1-\nu r^2,0,1)
\]

最终照明缩放：
\[
S(u,v)=\tilde{G}(u,v)\,V(u,v)
\]
作用到图像（灰度或 RGB）：
\[
I_{\mathrm{illum}}(u,v)=I(u,v)\,S(u,v)
\]

实现：`apply_illumination`，见 [imaging_utils_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/imaging_utils_torch.py#L39-L83)。

### 2.2 PSF：高斯核与 Airy（高斯近似）

#### 2.2.1 高斯 PSF（实现的精确形式）
采用固定大小 \(51\times 51\) 核（半径 25），以避免 `torch.compile` 因核大小变化而反复编译。

核函数：
\[
k(x,y)=\frac{1}{Z}\exp\Big(-\frac{x^2+y^2}{2\sigma^2}\Big),\quad Z=\sum_{x,y}\exp\Big(-\frac{x^2+y^2}{2\sigma^2}\Big)
\]
实现：`_gaussian_kernel_2d`，见 [psf_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/psf_torch.py#L6-L22)。

卷积采用 `conv2d`，reflect padding，通道分组卷积（groups=channels）。

#### 2.2.2 Airy PSF（当前实现为高斯近似）
当前代码没有实现严格的 Airy（贝塞尔函数）形式，而是用“第一零点半径” \(r_0\) 推一个高斯近似：
\[
\sigma_{\mathrm{airy}}\approx 0.42\,r_0
\]
\[
k_{\mathrm{airy}}(x,y)\approx \frac{1}{Z}\exp\Big(-\frac{x^2+y^2}{2\sigma_{\mathrm{airy}}^2}\Big)
\]
实现：`airy_kernel`，见 [psf_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/psf_torch.py#L25-L45)。

#### 2.2.3 L1 在 simulator 中的调用
在 `layer in {L1,L2}` 时依次：
1) `apply_illumination`
2) `apply_psf_blur`
3) （可选）自动曝光（见下一节）

实现：见 [simulator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/simulator_torch.py#L154-L188) 与 [simulator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/simulator_torch.py#L308-L337)。

### 2.3 自动曝光（Auto Exposure，工程归一化）

当 `auto_exposure` 为真时，代码计算图像平均亮度并施加增益：
- 灰度：\(m=\mathbb{E}[I]\)
- RGB：先计算亮度
  \[
\ell=0.2126R+0.7152G+0.0722B,\quad m=\mathbb{E}[\ell]
  \]
然后
\[
g=\min\Big(\frac{\mu_{\mathrm{target}}}{\max(m,\epsilon)},\;g_{\max}\Big),\quad I\leftarrow \mathrm{clip}(gI,0,1)
\]
实现：见 [simulator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/simulator_torch.py#L171-L188)。

---

## 3. L2：传感器与成像链（噪声、Bayer、ISP、遮挡）

L2 模拟“从线性强度到观测图像”的关键链路：噪声（Poisson + Gaussian）、Bayer mosaicing、demosaic、ISP tone mapping/sharpen/JPEG、遮挡扰动等。

### 3.1 两套噪声模型：`apply_camera_noise` 与 `apply_sensor_physics_dn`

仓库中存在两类噪声/传感器模型：
- `apply_camera_noise`：以 \([0,1]\) 强度为输入，直接输出 \([0,1]\)（用于快速相机噪声近似）
- `apply_sensor_physics_dn`：以“电子数—满阱—ADC 位深—黑电平—增益”建模，输出 DN（uint16）

实际 `simulator_torch` 在 Bayer 分支与 RGB 分支都调用 `apply_camera_noise`（而 `apply_sensor_physics_dn` 当前更多用于更严格的 RAW 语义/未来扩展）。以代码为准：见 [simulator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/simulator_torch.py#L189-L211)。

#### 3.1.1 相机噪声近似模型（Poisson + Gaussian）
输入：线性强度 \(x\in[0,1]\)。先加暗偏置并饱和：
\[
x\leftarrow \mathrm{clip}(x+d,0,1),\quad x\leftarrow \min(x,s)
\]
其中 \(d=\texttt{dark\_offset}\)、\(s=\texttt{saturation\_level}\)（均在 \([0,1]\)）。

令 \(\mathrm{ppp}\) 为 `photons_per_pixel`（每像素平均光子/电子规模因子）。令：
\[
\Lambda = x\cdot \mathrm{ppp}
\]
shot noise：
\[
Y_{\mathrm{shot}}=\frac{\mathrm{Poisson}(\Lambda)}{\mathrm{ppp}}
\]
read noise（高斯）：
\[
\sigma_{\mathrm{read}}=\frac{\mathrm{rn}_e}{\mathrm{ppp}},\quad \eta\sim\mathcal{N}(0,\sigma_{\mathrm{read}}^2)
\]
\[
Y = Y_{\mathrm{shot}} + \eta,\quad Y\leftarrow \mathrm{clip}(Y,0,1)
\]
实现：见 [noise_model_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/noise_model_torch.py#L41-L55)。

#### 3.1.2 电子域 + ADC 的 DN 模型（更严格）
输入 \(x\in[0,1]\)，设：
- `exposure_e_at_1`：当 \(x=1\) 时期望电子数（曝光标尺）
- `full_well_e`：满阱容量（电子数）
- `saturation_level`：满阱利用比例（\(\in[0,1]\)）
- `dark_offset_frac`：暗电流/offset 以“满阱比例”加入
- `gain_e_per_dn`：每 DN 对应电子数（增益）
- `black_level_dn`：黑电平（DN）
- `adc_bit_depth`：ADC 位深（8–16）

先定义饱和电子数：
\[
E_{\mathrm{sat}}=\mathrm{full\_well}_e\cdot \mathrm{clip}(\mathrm{saturation\_level},0,1)
\]
期望电子数：
\[
E_{\mathrm{mean}} = x\cdot \mathrm{exposure\_e\_at\_1} + \mathrm{clip}(\mathrm{dark\_offset\_frac},0,1)\cdot E_{\mathrm{sat}}
\]
并截断到 \(E_{\mathrm{sat}}\)：
\[
E_{\mathrm{mean}}\leftarrow \min(E_{\mathrm{mean}},E_{\mathrm{sat}})
\]
Poisson shot noise：
\[
E_{\mathrm{noisy}} \sim \mathrm{Poisson}(E_{\mathrm{mean}})
\]
加 read noise：
\[
E_{\mathrm{noisy}}\leftarrow E_{\mathrm{noisy}}+\mathcal{N}(0,\mathrm{read\_noise}_e^2)
\]
再截断到饱和：
\[
E_{\mathrm{noisy}}\leftarrow \min(E_{\mathrm{noisy}},E_{\mathrm{sat}})
\]
转换为 DN：
\[
\mathrm{DN}=\frac{E_{\mathrm{noisy}}}{\mathrm{gain\_e\_per\_dn}}+\mathrm{black\_level\_dn}
\]
量化与位深截断：
\[
\mathrm{DN}_q=\mathrm{clip}(\mathrm{round}(\mathrm{DN}),0,2^{b}-1)
\]
实现：见 [noise_model_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/noise_model_torch.py#L58-L98)。

### 3.2 Bayer CFA 与双线性去马赛克

#### 3.2.1 Bayer 掩膜
按 RGGB/BGGR/GRBG/GBRG 生成三通道采样掩膜 \(M_R,M_G,M_B\in\{0,1\}^{H\times W}\)，实现：`bayer_mask`，见 [bayer_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/bayer_torch.py#L5-L33)。

#### 3.2.2 RGB → Mosaic
对 RGB 线性图 \(I\in[0,1]^{H\times W\times 3}\)：
\[
I_{\mathrm{mos}}(u,v)=I_R(u,v)M_R(u,v)+I_G(u,v)M_G(u,v)+I_B(u,v)M_B(u,v)
\]
实现：`rgb_to_bayer_mosaic`，见 [bayer_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/bayer_torch.py#L36-L66)。

#### 3.2.3 双线性去马赛克（normalized convolution）
代码对每个通道做“带 mask 的归一化卷积”：
给定核
\[
K=\begin{bmatrix}
0.25&0.5&0.25\\
0.5&1.0&0.5\\
0.25&0.5&0.25
\end{bmatrix}
\]
对通道已知值图 \(X_c = I_{\mathrm{mos}} \cdot M_c\)，mask 为 \(M_c\)，则插值：
\[
\hat{I}_c=\frac{K*(X_c)}{\max(K*(M_c),\epsilon)}
\]
实现：`demosaic_bilinear` 的 `_interp`，见 [bayer_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/bayer_torch.py#L91-L116)。

### 3.3 ISP：白平衡、CCM、tone curve、锐化、JPEG 回环

ISP 对象由 `ISPConfig` 定义，核心函数 `linear_rgb_to_srgb_uint8` 以线性 RGB（\([0,1]\)）为输入，输出 uint8 sRGB。

#### 3.3.1 白平衡（WB）
\[
I_{\mathrm{wb}}(u,v,c)=\mathrm{clip}(I(u,v,c)\cdot \mathrm{wb}_c,0,1)
\]
实现：`_apply_wb`，见 [isp_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/isp_torch.py#L13-L21)。

#### 3.3.2 色彩校正矩阵（CCM）
对每像素向量 \(\mathbf{i}\in\mathbb{R}^3\)：
\[
\mathbf{i}'=\mathrm{clip}( \mathbf{i} M^\top, 0, 1 )
\]
实现：`_apply_ccm`，见 [isp_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/isp_torch.py#L23-L49)。

#### 3.3.3 Tone curve（包含 filmic/Hable）
支持：
- 线性：\(y=x\)
- Gamma：\(y=\mathrm{clip}(x^{1/\gamma},0,1)\)
- Reinhard：\(y=\mathrm{clip}(x/(1+x),0,1)\)
- Filmic/Hable（代码常数 \(A,B,C,D,E,F\)）：
  \[
  y=\mathrm{clip}\Big(\frac{x(Ax+CB)+DE}{x(Ax+B)+DF}-\frac{E}{F},0,1\Big)
  \]
实现：`_tone_curve`，见 [isp_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/isp_torch.py#L51-L70)。

#### 3.3.4 Unsharp mask（反遮罩锐化）
先用高斯核得到模糊 \(B\)，再：
\[
I_{\mathrm{sharp}} = \mathrm{clip}( I + a(I-B), 0, 1)
\]
其中 \(a=\texttt{sharpen\_amount}\)。
实现：`_unsharp_mask`，见 [isp_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/isp_torch.py#L86-L118)。

#### 3.3.5 JPEG 回环（可选）
若启用 `jpeg_roundtrip`，则将 uint8 图像送入 PIL 做 JPEG 编码/解码，再回到 uint8。此步骤是 CPU 逐样本循环（工程限制），实现：见 [isp_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/isp_torch.py#L147-L170)。

### 3.4 遮挡（Occlusion）：随机 blob 的乘性衰减

对每个 blob \(i\)，随机中心 \((c_x,c_y)\)、半径 \(r_i\)、alpha \(a_i\in[0.2,0.8]\)。在 blob 区域内，构造 per-blob alpha map：
\[
A_i(u,v)=\begin{cases}
a_i,&(u-c_x)^2+(v-c_y)^2\le r_i^2\\
1,&\text{otherwise}
\end{cases}
\]
多个 blob 叠加采用乘积：
\[
A(u,v)=\prod_i A_i(u,v)
\]
对灰度/彩色图像乘性应用：
\[
I'(u,v)=I(u,v)\cdot A(u,v)
\]
实现：`apply_occlusion`（`final_mask = prod(blob_alpha_map)`），见 [imaging_utils_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/imaging_utils_torch.py#L86-L163)。

---

## 4. 环半径解析标注：\(r_m^2 = \frac{m\lambda R}{n}\) 与散光轴向版本

环半径解析式在本仓库既用于标签中的环半径序列字段，也用于约束与可观测性诊断。

### 4.1 各向同性解析式
对干涉级次（环序） \(m=1,2,\dots\)：
\[
r_m^2=\frac{m\lambda R}{n},\quad r_m=\sqrt{\frac{m\lambda R}{n}}
\]
像素半径：
\[
r_{m,\mathrm{px}} = \frac{r_m}{p}
\]
实现：`compute_ring_radii_px`，见 [ring_radii.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/ring_radii.py#L24-L54)。

宽谱情形使用 `white_center_wavelength_m` 作为 \(\lambda\)（解析标签的参考波长），实现：同函数 `lam = params.get("white_center_wavelength_m", params["wavelength_m"])`。

### 4.2 散光（轴向）解析式与等效半径
当 \(R_x\ne R_y\) 时：
\[
r_{x,m}^2=\frac{m\lambda R_x}{n},\quad r_{y,m}^2=\frac{m\lambda R_y}{n}
\]
并给出“径向方法可用”的等效半径（像素域）：
\[
r_{\mathrm{eq,px}}=\sqrt{\frac{r_{x,\mathrm{px}}^2+r_{y,\mathrm{px}}^2}{2}}
\]
实现：`compute_ring_radii_px_axes`，见 [ring_radii.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/ring_radii.py#L57-L88)。

### 4.3 视场内环数与条纹计数约束

#### 4.3.1 视场内环数（in-FOV rings）
给定像素半径范围 \([r_{\min},r_{\max}]\)，统计满足的环数：
\[
\#\{m: r_{m,\mathrm{px}}\in[r_{\min},r_{\max}]\}
\]
实现：`count_rings_in_fov`，见 [ring_radii.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/ring_radii.py#L144-L158)。

#### 4.3.2 约束策略：重采样 \(R\)
当启用约束 `enforce_rings_in_fov` 时，代码在最多 `max_tries` 次内重采样 \(R\sim U(R_{\min},R_{\max})\)，直到满足最小环数 `min_rings`（以及可选的 fringe_count 范围）。

实现：`rendering/constraints.py`，见 [constraints.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/rendering/constraints.py#L19-L83)。

#### 4.3.3 fringe_count 的工程定义
代码用
\[
\mathrm{fringe\_count}(r_{\max})=\frac{n\,r_{\max}^2}{\lambda R}
\]
其中 \(r_{\max}=r_{\max,\mathrm{px}}\,p\)。

该量可以理解为“到半径 \(r_{\max}\) 为止可达到的最高级次 \(m\)”（由 \(r_m^2=m\lambda R/n\Rightarrow m=n r^2/(\lambda R)\)）。
实现：见 [constraints.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/rendering/constraints.py#L73-L77)。

---

## 5. 部分相干诊断：每级次相干包络与可观测性分箱（Measurability）

为了避免“几何上存在但物理上不可见”的样本污染主统计，本仓库实现了基于谱积分的可观测性诊断与分箱。

### 5.1 每级次相干幅度（coherence magnitude by order）

对每个级次 \(m\) 的等效半径 \(r_{\mathrm{eq}}\)，构造一个等效厚度（工程近似）：
- 用解析关系反推出 \(R_{\mathrm{eff}}\)：
  \[
  r_{\mathrm{eq}}^2 \approx \frac{m\lambda R_{\mathrm{eff}}}{n}\Rightarrow
  R_{\mathrm{eff}}\approx \frac{n r_{\mathrm{eq}}^2}{m\lambda}
  \]
- 再用
  \[
  t(r)=t_0+\frac{r^2}{2R_{\mathrm{eff}}}
  \]
得到相位系数：
\[
\texttt{phase\_coeff}(m)=4\pi n\,t(r)
\]

在谱权重 \(w_k\) 下计算复数相干积分：
\[
z_m=\sum_k w_k \exp\Big(i\big(\frac{\texttt{phase\_coeff}(m)}{\lambda_k}+\phi_0\big)\Big)
\]
定义相干幅度（本实现中权重已归一化，因此无需再除以 \(\sum_k w_k\)）：
\[
\mathrm{coh}(m)=|z_m|\in[0,1]
\]
并给出有效可见度：
\[
V_{\mathrm{eff}}(m)=V\cdot \mathrm{coh}(m)
\]

实现：`coherence_magnitude_by_order`，见 [ring_radii.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/ring_radii.py#L91-L141)。

### 5.2 可观测性摘要与分箱

对 `rings_in_fov` 的各级次收集 \(V_{\mathrm{eff}}(m)\) 列表，计算分位数统计（p10/p50/p90/min/max/mean），并用中位数 p50 做分箱：
- good：\(\ge 0.25\)
- medium：\(\ge 0.10\)
- weak：\(\ge 0.03\)
- unmeasurable：\(<0.03\)

实现：`summarize_fringe_measurability` 与 `measurability_bin_from_visibility_eff`，见 [measurability.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/measurability.py#L41-L119)。

协议含义：
- 该分箱不是“真实世界可观测性的绝对判据”，而是一个稳定、可复现、可报告的**协议诊断工具**。
- Benchmark 主结果应至少按 `by_measurability_bin` 报告，以分离“物理不可观测导致的失败”和“算法能力不足导致的失败”。

---

## 6. 数据集生成：从配置到样本、从样本到标签

### 6.1 生成入口与 manifest
入口脚本：`generate_dataset_torch.py`，会：
- 读取 YAML 配置
- 将解析后的配置写入 `dataset_config_resolved.yaml`
- 调用 `generate_dataset_once_then_split_torch`
- 产出 `manifest.json`（记录 tracks 与 splits）

实现：见 [generate_dataset_torch.py](file:///root/autodl-tmp/Newtons_rings/generate_dataset_torch.py#L19-L79)。

### 6.2 split 命名与 domain 语义
Torch generator 支持两种 split 体系：
- `dataset.domains`：形如 `domain_name/{train,val,test}` 的多域组织
- `dataset.named_splits`：兼容 v3 的 `test_ood_*` 命名

实现：见 [dataset_generator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/dataset_generator_torch.py#L19-L71)。

### 6.3 标签结构（Label Schema）与 v3 字段

每个样本 label 至少包含：
- `split,index,seed,layer,policy`
- `image`：当前评测使用的观测路径（支持 cross-track view）
- `images`：多轨道路径字典
- `sim_params`：渲染实际使用的参数（包含物理 GT 与 nuisance）
- `ring_radii_px`：解析环半径序列（像素域）
- `fringe_gt`：视场内环集合与可观测性相关字段（coherence/measurability）
- `domains`：可诊断 domain 标签（light/cam/sensor/optics/isp/track）
- `obs_meta`：观测语义元数据（RAW/ISP 等）

实现路径：
- 单样本渲染与标签构建：`rendering/single_sample_torch.py` 中 `render_one_sample_torch` 与 `save_results_torch`，见 [single_sample_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/rendering/single_sample_torch.py#L17-L127) 与 [single_sample_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/rendering/single_sample_torch.py#L172-L285)。
- domain/obs_meta 构建：见 [label_builder.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/label_builder.py#L69-L201)。

### 6.4 关于随机数与可复现性（Torch batched 版本的关键取舍）
在 `generate_domain_split_torch_batched` 中：
- 每个样本有独立 `batch_seeds[idx]`
- 但 GPU 批量渲染时使用单个 `torch.Generator` 并以 batch 首 seed 初始化，噪声序列随渲染推进（统计上正确且可复现，但不严格等价于“逐样本独立 RNG 状态”的串行版本）

这属于工程折中：兼顾可复现与吞吐。实现处有明确注释（虽本文档不依赖注释，但建议内部注意该语义）。

实现：见 [dataset_generator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/dataset_generator_torch.py#L252-L269)。

---

## 7. 评测实现：输入、输出字段与指标（以代码为准）

本项目的核心评测逻辑由 [evaluate.py](file:///root/autodl-tmp/Newtons_rings/benchmark/evaluate.py) 实现。本文档只描述仓库当前可直接生成/评测的内容。

### 7.1 数据组织（当前生成器实际写盘结构）
标准目录结构（由 Torch 生成器直接产出）：
```
DATASET_DIR/
├── images_raw/{domain}/{train,val,test}/*.png
├── images_srgb/{domain}/{train,val,test}/*.png
├── sequences_raw/{domain}/{train,val,test}/000123/0000.png   # 可选（启用 dataset.sequence 时）
├── sequences_srgb/{domain}/{train,val,test}/000123/0000.png  # 可选（启用 dataset.sequence 时）
├── labels/{domain}_{split}.jsonl
├── dataset_config_resolved.yaml
└── manifest.json
```
实现：图像/序列写盘见 [single_sample_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/rendering/single_sample_torch.py#L52-L127) 与 [sequence_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/rendering/sequence_torch.py#L9-L56)。

### 7.2 预测输出字段（pred JSON）
评测脚本按字段是否存在来启用对应指标：
- `pred_R_m`：曲率半径预测（m）
- `pred_center_x_px, pred_center_y_px`：中心预测（像素坐标）
- `pred_ring_radii_px`：可选的环半径预测序列（升序 list，像素半径）

### 7.3 评测指标：公式与实现

#### 7.3.1 曲率半径相对误差
\[
e_R=\frac{| \hat{R}-R |}{\max(R,\epsilon)}
\]
实现：`rel_err = abs(R_pred - gt.R_m) / max(gt.R_m, 1e-12)`，见 [evaluate.py](file:///root/autodl-tmp/Newtons_rings/benchmark/evaluate.py#L265-L268)。

#### 7.3.2 中心欧氏像素误差
\[
e_C=\sqrt{(\hat{x}_0-x_0)^2+(\hat{y}_0-y_0)^2}
\]
实现：`center_err = hypot(x_pred - gt.x0_px, y_pred - gt.y0_px)`，见 [evaluate.py](file:///root/autodl-tmp/Newtons_rings/benchmark/evaluate.py#L270-L274)。

#### 7.3.3 环半径序列 MAE（可选，前 K）
当预测中提供 `pred_ring_radii_px` 且 label 中存在环半径列表时，评测前 \(K=\min(|pred|,|gt|)\) 个的 MAE：
\[
e_{\mathrm{rings}}=\frac{1}{K}\sum_{i=1}^{K}\big|\hat{r}_i-r_i\big|
\]
实现：见 [evaluate.py](file:///root/autodl-tmp/Newtons_rings/benchmark/evaluate.py#L292-L307)。

#### 7.3.4 环集合匹配的 Precision/Recall/F1（可选）
当预测中提供 `pred_ring_radii_px` 且 label 中存在视场内环集合时，评测会在像素容忍度下做集合匹配并计算 P/R/F1，并统计匹配对的平均绝对误差。

实现：见 [evaluate.py](file:///root/autodl-tmp/Newtons_rings/benchmark/evaluate.py#L308-L374)。

#### 7.3.5 汇总统计
对每个误差数组输出：`mean`、`p50`、`p95`、`max`、`n`。

实现：`_compute_summary_stats`，见 [evaluate.py](file:///root/autodl-tmp/Newtons_rings/benchmark/evaluate.py#L215-L226)。

### 7.4 分组报告（domain / measurability / track 等）
评测脚本支持按多种键分组输出（light_mode、spectrum_id、camera_profile、policy、view_track、以及 v3 diagnosable domains 和 measurability_bin）。

实现：`main()` 中 `split_report["by_*"]` 结构，见 [evaluate.py](file:///root/autodl-tmp/Newtons_rings/benchmark/evaluate.py#L464-L486) 及后续分组逻辑。

---

## 8. “实现即协议”：关键文件索引（方便审计）

**物理与渲染**
- 干涉积分、相干长度/衰减： [spectral_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/spectral_torch.py)
- 网格与照明/遮挡/量化： [imaging_utils_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/imaging_utils_torch.py)
- PSF： [psf_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/psf_torch.py)
- Bayer 与 demosaic： [bayer_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/bayer_torch.py)
- 噪声： [noise_model_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/noise_model_torch.py)
- ISP： [isp_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/isp_torch.py)
- 主模拟器： [simulator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/core/simulator_torch.py)

**解析 GT 与可观测性**
- 环半径解析式、相干包络： [ring_radii.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/ring_radii.py)
- 可观测性分箱： [measurability.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/measurability.py)

**数据与标签**
- 标签构建（domains/obs_meta）： [label_builder.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/label_builder.py)
- 生成器（batched）： [dataset_generator_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/dataset_generator_torch.py)
- 单样本渲染与保存： [single_sample_torch.py](file:///root/autodl-tmp/Newtons_rings/src/newton_rings_torch/rendering/single_sample_torch.py)

**Benchmark**
- 评测实现： [evaluate.py](file:///root/autodl-tmp/Newtons_rings/benchmark/evaluate.py)

---

## 9. 额外说明：基线中的“物理损失”与主仿真模型的关系

仓库中部分 baseline（PINN 类）实现了简化的物理一致性损失（例如使用 \(\sin^2(\cdot)\) 形式或对归一化坐标做近似），这些**不等同于**主模拟器的前向模型；它们属于“训练时的 inductive bias”，其公式不应被当作数据生成的 ground-truth 物理方程。

对应代码：`baselines/rgb/dl/pinn_framework.py` 的 `calculate_physics_loss`，见 [pinn_framework.py](file:///root/autodl-tmp/Newtons_rings/baselines/rgb/dl/pinn_framework.py#L21-L62)。
