### Newton Rings Benchmark v3.0 路线图（Optica + TPAMI 双顶刊）

本路线图用于把当前 v2.x 的生成器升级为 **可发表顶刊的“全链路 forward model benchmark”**：  
**Physics → Spectrum → Camera QE → Sensor(CFA+Noise+FPN) → ISP → (RAW/sRGB 双 Track)**，并提供可诊断的多域 OOD 评测协议。

> 核心理念：不是“看起来像”，而是“**可复现、可解释、可诊断、可扩展、可校准（后续可对齐真实数据）**”。

---

## 目标产物（v3.0 必须交付）

- **双 Track 输出**（paired, 同一物理场景同一 GT）  
  - **Track-RAW**：线性、物理意义明确（Bayer mosaic 或 demosaic 前后可配）  
  - **Track-sRGB**：模块化 ISP 后的 8-bit PNG（可控 artifacts）
- **标准化参数树与标签**（JSONL）  
  - `gt.*`：R/Rx/Ry/center/n/t0/tilt…（可验证）  
  - `nuisance.*`：light SPD/coherence、QE family、sensor FPN instance、optics PSF、ISP params…  
  - `domains.*`：light/cam/optics/isp/sensor_instance/policy
- **多域 OOD 评测协议**：test 目录拆分（而非混合）  
  - `test_iid`, `test_ood_light`, `test_ood_cam`, `test_ood_optics`, `test_ood_isp`, `test_ood_sensor_instance`
- **非自证物理验证**：基于图像测量恢复 r^2–k 并反推 R（RAW & sRGB 两 Track 都要能跑）

---

## v3.0 实现里程碑（建议团队 4–6 周）

### Milestone A：Spectrum（Week 1）
- 光源 SPD 模板库（LED/卤素/钠灯/滤光片/窄带/单色）
- 支持 CSV SPD 导入（hash/版本记录）
- 有限相干：用复相干度 \(\\gamma(\\Delta)\\) 或等效的谱积分复数和，自动产生高阶环对比度衰减

### Milestone B：Camera QE Families（Week 1–2）
- Cam-A/Cam-B/Cam-C（固定 family id，曲线可追溯）
- CSV QE 导入（hash/版本记录）
- OOD-Cam 语义化：换 family，而非随机扰动

### Milestone C：Sensor + FPN（Week 2–3）
- Bayer CFA（RGGB/BGGR/GRBG/GBRG）
- 噪声顺序严格：linear → shot → read → black level → saturation → ADC
- 相机实例级 FPN：PRNU/DSNU（instance 固定、可 disjoint）
- instance-disjoint split policy（避免“相机指纹泄漏”）

### Milestone D：ISP（Week 3–4）
- demosaic（bilinear baseline + 可选 edge-aware）
- WB / CCM
- tone curve（可选：线性、gamma、简单 filmic）
- sharpen（unsharp mask）
- compress（可选：JPEG round-trip，仍保存 PNG）
- OOD-ISP：换 tone/WB/压缩/锐化策略

### Milestone E：Benchmark Protocol & Evaluation（Week 4–6）
- paired RAW/sRGB 数据结构与 manifest
- 评测脚本按域分组出表（light/cam/optics/isp/sensor_instance）
- baseline：RadialFit（RAW/sRGB）、CNN baseline（占位脚手架）
- 低数据效率实验脚手架（100/200/500…）

---

## 数据结构建议（v3.0）

```
dataset_dir/
  images_raw/{train,val,test_*}/000123.png        # 16-bit (mosaic) or 16-bit linear RGB
  images_srgb/{train,val,test_*}/000123.png      # 8-bit sRGB PNG
  labels/{train,val,test_*}.jsonl
  camera_instances/instance_000/*.npz            # PRNU/DSNU patterns (可选落盘)
  dataset_config_resolved.yaml
  manifest.json
```

---

## 注意事项（顶刊审稿常见质疑点）

- **“模拟真实性”**：必须提供非自证验证 + 敏感性分析（输出统计 vs 参数扰动）
- **“泄漏/shortcut”**：FPN/ISP 都可能产生捷径，必须提供 instance-disjoint 与 domain-disjoint 测试
- **“可复现”**：每个样本写入 seed + domain ids；所有模板（SPD/QE）写入版本 hash


