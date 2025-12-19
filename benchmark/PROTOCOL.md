# NewtonRingsBench v3.0 — Benchmark Protocol (Optica + TPAMI)

本协议定义一个**顶刊级 Newton's Rings 模拟 benchmark**，核心不是某一个固定波长，而是：

- **物理-成像闭环 forward model**：Physics → Spectrum(相干/谱积分) → Camera QE → Sensor(RAW) → ISP(sRGB)
- **多 Track、同一 GT**：同一物理 GT 在 RAW / sRGB / FFT /（可选）Sequence 下的鲁棒泛化与低数据效率
- **可诊断域移位（OOD taxonomy）**：以语义域（light/cam/optics/isp/sensor_instance）为轴做可解释 shift
- **防捷径协议**：instance-disjoint + Cross-Track + 可控 nuisance，避免模型“背答案/背指纹”

---

## 1. 数据集组织（v3，paired multi-track）

每个数据集目录（`DATASET_DIR`）建议包含：

```
DATASET_DIR/
├── images_raw/{train,val,test_*}/*.png        # 16-bit PNG（打包 RAW DN，见 obs_meta.raw）
├── images_srgb/{train,val,test_*}/*.png       # 8-bit PNG（ISP 后 sRGB）
├── images_fft/{train,val,test_*}/*.png        # (可选) 8-bit PNG（log-spectrum）
├── sequences_srgb/{train,val,test_*}/000123/0000.png  # (可选) 时序帧
├── sequences_raw/{train,val,test_*}/000123/0000.png   # (可选) 时序帧
├── labels/{split}.jsonl
├── dataset_config_resolved.yaml
└── manifest.json
```

### v3 splits（taxonomy）

v3 推荐使用**目录即协议**的可诊断测试拆分（示例）：

- `train`, `val`, `test_iid`
- `test_ood_light_type`, `test_ood_light_bandwidth`, `test_ood_light_shape`
- `test_ood_cam`
- `test_ood_optics`
- `test_ood_isp`
- `test_ood_sensor_instance`
- `test_ood_compound`（多域复合 shift）

`manifest.json` 的 `splits` 字段列出实际存在的 split 与样本数。

---

## 2. 标签规范（Label Schema, JSONL）

每行一个样本，必须包含：

| 字段 | 类型 | 说明 |
|---|---|---|
| `split` | string | split 名称（支持 v3 named splits） |
| `index` | int | split 内 0-based 索引 |
| `seed` | int | 每样本随机种子（可复现） |
| `image` | string | **评测输入用**的当前观测路径（用于 Cross-Track view） |
| `images` | dict | 多 track 路径映射：`{"raw": "...", "srgb": "...", "fft": "..."}` |
| `layer` | string | `L0/L1/L2`（通常为 `L2`） |
| `policy` | string | `iid/ood`（或 `unknown`） |
| `sim_params` | dict | 生成参数（含物理 GT 与 nuisance；见“允许输入/防捷径”） |
| `domains` | dict | **可诊断域标签**（v3 强制） |
| `obs_meta` | dict | **观测语义元数据**（RAW/ISP/FFT 语义，v3 强制） |

#### 2.1 物理 GT（`sim_params` 必需字段）

- `curvature_radius_m`：曲率半径 \(R\)
- `center_dx_px`, `center_dy_px`：中心偏移（相对于图像中心）
- `pixel_size_m`, `image_height`, `image_width`
- `refractive_index`
- `wavelength_m`：**有效参考波长**（对 family/SPD，记录为采样谱的 center）

中心坐标定义：

```
x0 = (W - 1) / 2 + center_dx_px
y0 = (H - 1) / 2 + center_dy_px
```

#### 2.2 可诊断域标签（`domains.*`）

推荐字段（可扩展，但含义必须稳定）：

- `domains.light`：
  - `family_id`（语义类型，如 `halogen/led_white/led_narrowband/sodium`）
  - `shape`（如 `gaussian/multipeak/lorentzian`）
  - `bandwidth_bin`（离散桶，如 `narrow/medium/broad`，仅用于分组报告）
  - `spectrum_id`（稳定 id）
  - `sha256`（采样谱 meta hash 或 CSV hash）
  - `anchor`（bool，是否属于 anchor domain，如 589.3nm 钠灯线）
- `domains.cam`：
  - `family_id` / `profile_id`（Cam-A/B/C 等）
  - `qe_source`（builtin/csv）
  - `qe_sha256`（csv 时）
- `domains.sensor`：
  - `sensor`（bayer/none）
  - `cfa_pattern`
  - `instance_id`（用于 instance-disjoint）
- `domains.optics`：`psf_model`（gaussian/airy）等
- `domains.isp`：`tone_curve/jpg/sharpen` 等策略 id（用于 OOD-ISP）
- `domains.track`：当前输入 track（`raw/srgb/fft/image`，用于 view）

#### 2.3 观测语义元数据（`obs_meta.*`）

RAW track（`obs_meta.raw`）必须记录：

- `adc_bit_depth`
- `black_level_dn`
- `gain_e_per_dn`
- `full_well_e`
- `pack_16bit`（bool）
- `pack_shift`（例如 12-bit 打包到 uint16 的左移位数）

sRGB track（`obs_meta.srgb`）必须记录 ISP 策略（tone/gamma/sharpen/jpeg 等），以便 OOD-ISP 可诊断。

FFT track（`obs_meta.fft`）建议记录：输入源（raw/srgb）、是否 log-spectrum、归一化方式等。

---

## 3. 任务体系（Tasks）

### T1：曲率半径回归（R regression）
- **输入**：单帧观测（由协议指定 track）
- **输出**：`pred_R_m`
- **GT**：`sim_params.curvature_radius_m`

### T2：中心定位（Center）
- **输入**：单帧观测
- **输出**：`pred_center_x_px`, `pred_center_y_px`
- **GT**：由 `center_dx_px/center_dy_px` 推出

### T3：环半径序列重建（Ring radii sequence）
- **输入**：单帧观测
- **输出**：`pred_ring_radii_px`（升序列表，像素半径）
- **GT**：`ring_radii_px.rings[*].r_px`（或 axis-aware 版本）

### T4：条纹检测/有效条纹评估（Fringe detection）
以“半径集合检测”形式定义（轻量但可顶刊）：
- **输出**：同 `pred_ring_radii_px`
- **评测**：与 `fringe_gt.rings_in_fov[*].r_eq_px` 做容忍匹配得到 Precision/Recall/F1
- **诊断**：`fringe_gt.coherence` 提供由谱积分推导的相干包络（解释高阶环消失）

（可选更强版本）像素级 mask / 径向峰位序列可在后续版本追加。

---

## 4. Cross-Track 协议（RAW↔sRGB）

Cross-Track 不复制图片，只通过“view labels”重写 `image` 字段：

```
DATASET_DIR/
  views/
    raw2srgb/
      labels/{split}.jsonl   # image 指向 train/val=raw，test*=srgb
      manifest.json
      protocol.json
```

生成方式：

```bash
python tools/make_protocol_view.py --dataset_dir DATASET_DIR --preset raw2srgb
python tools/make_protocol_view.py --dataset_dir DATASET_DIR --preset srgb2raw
```

评测时对 `--labels_dir DATASET_DIR/views/<name>/labels` 运行 baseline/evaluate。

### 4.1 低数据效率（Few-shot）协议（P1）

在保持 split 语义不变的情况下，通过 view 对训练集做确定性子采样：

```bash
# 例：训练集只用 100 张（val/test 不变），并记录被选中的 index 列表到 view/manifest.json
python tools/make_protocol_view.py --dataset_dir DATASET_DIR --name raw2srgb_100 --preset raw2srgb --limit train=100 --limit_seed 2025
```

推荐报告：train={50,100,200,500,...} 的性能曲线（同一 `limit_seed` 保证可复现）。

---

## 5. 防捷径与允许输入（Top-tier 强约束）

为保证 benchmark 的科学性与可比性，**方法默认只允许使用观测与必要的公共常量**：

- **允许输入（默认）**：
  - 观测图像（由 `image` 指向的 track）
  - `pixel_size_m`、`image_width/height`（几何常量）
  -（可选）`refractive_index` 与 `wavelength_m`：若任务设置为“已知实验条件”，可作为公共常量提供

- **禁止/不建议作为模型输入**（仅用于评测与诊断）：
  - `sim_params` 中除公共常量外的字段（如 `curvature_radius_m`、噪声/ISP/光谱采样参数等）
  - `domains.*` 与 `obs_meta.*`（这些用于分域报告与复现，不应喂给模型“作弊”）

此外必须采用：

- **instance-disjoint**：train/val/test 的 `domains.sensor.instance_id` 不重叠（防相机指纹泄漏）
- **按域分组报告**：所有主结果必须按 taxonomy splits 与 `domains.*` 分组汇总

---

## 6. 提交格式（Predictions）

每个 split 一个 `pred_{split}.jsonl`，每行包含：

```json
{
  "index": 12,
  "pred_R_m": 0.123,
  "pred_center_x_px": 255.1,
  "pred_center_y_px": 260.7,
  "pred_ring_radii_px": [31.2, 44.8, 54.1],
  "t4_match_tol_px": 2.0
}
```

---

## 7. 统计与报告要求（顶刊）

- IID vs 各 OOD 子域（type/bandwidth/shape/cam/optics/isp/sensor_instance）分别报告
- Cross-Track（raw2srgb / srgb2raw）单独报告
- 95% CI（bootstrap 推荐）+ ≥3 seeds 的稳定性
- 必须汇报 failure cases（Top-K outliers）并与 `domains.*` 对齐定位域移位来源

---

## 8. Changelog

- **v3.0**：paired RAW/sRGB + 可诊断 OOD taxonomy + Cross-Track views + T1–T4 + obs_meta/domains 规范
