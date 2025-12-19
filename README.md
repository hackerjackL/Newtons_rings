### Newton Rings 模拟数据生成器（可复现 / 可配置 / 带标签）

本项目提供一个**牛顿环（Newton's Rings）模拟数据生成器**，用于论文级实验：多参数采样、可复现随机种子、输出 PNG 图像 + JSONL 标签（包含全部物理/成像/噪声参数），并可选输出厚度/相位等 GT maps。另附物理一致性自动验证脚本（\(r_m^2\)–\(m\) 线性与 \(R\) 回归）。

---

School of Science, Cao, TianJin University of Commerce, AIboat project
### 安装

建议使用虚拟环境（Conda/venv 均可），然后：

```bash
pip install -r requirements.txt
```

---

### 一键生成数据集（PNG + JSONL 标签）

默认配置在 `configs/newton_rings_default.yaml`：

```bash
python generate_dataset.py --config configs/newton_rings_default.yaml
```

生成结果默认在 `out/newton_rings_sim/`：

- `images/{train,val,test}/*.png`
- `labels/{train,val,test}.jsonl`（每行一个样本，含参数与GT）
- `dataset_config_resolved.yaml`（落盘的最终配置，便于复现实验）
- （可选）`maps/{split}/*_t.npy`、`*_phi.npy`、`*_ideal.npy`

---

### RGB 相机版（v1.1/v1.2：推荐用于顶刊 benchmark）

本项目同时支持 **灰度强度观测** 与 **RGB 相机观测** 两条 Track：

- **灰度 Track**：直接输出单通道强度图（更“物理纯净”）。
- **RGB Track**：对光谱做积分并乘以相机 **RGB 谱响应**（真·相机观测，不是把灰度复制成 3 通道），再经过 WB/噪声等链路输出 RGB PNG。

直接用以下配置文件开跑：

- `configs/vis512_rgb_monochrome_v11.yaml`：单色（如 589.3nm）RGB 相机观测
- `configs/vis512_rgb_narrowband_v11.yaml`：窄带随机 λ 的 RGB 相机观测
- `configs/vis512_rgb_white_v11.yaml`：白光（高斯谱积分）RGB 相机观测
- `configs/vis512_rgb_ood_camlight_v12.yaml`：v1.2 强 OOD（val/test 同时做 **OOD-Light** 与 **OOD-Cam**）

### 物理一致性验证（建议写进论文的“模拟正当性”）

对生成出的标签做解析式一致性检查（不依赖图像测量）：

```bash
python verify_physics.py --labels out/newton_rings_sim/labels/train.jsonl
```

输出包括：
- \(r_m^2\)–\(m\) 线性拟合 \(R^2\)
- 用斜率反推曲率半径 \(R\) 的相对误差统计

---

### 设计原则（顶刊审稿关心的点）

- **可解释参数**：YAML 中每个参数都有明确物理/成像意义与范围。
- **三层复杂度**：L0（理想干涉）→ L1（成像PSF/照明）→ L2（泊松-高斯噪声/量化/饱和/遮挡），便于消融。
- **可复现**：配置 + 全局 seed + 每样本 seed 记录在 JSONL。
- **可扩展**：后续可加入波光学PSF、多谱/有限相干更精细模型、或引入真实相机噪声统计。


