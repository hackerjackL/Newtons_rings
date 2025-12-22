# Domain-Based Dataset Structure (v4.0)

## 概述

v4.0 完全重构了数据集结构，采用 **domain-based** 设计，每个 domain 都有独立的 train/val/test splits，完全符合顶刊 benchmark 标准。

---

## 新结构

### 目录结构

```
out/vis512_v4_publication/
├── labels/
│   ├── iid_train.jsonl
│   ├── iid_val.jsonl
│   ├── iid_test.jsonl
│   ├── wavelength_blue_train.jsonl
│   ├── wavelength_blue_val.jsonl
│   ├── wavelength_blue_test.jsonl
│   └── ... (其他domains)
├── images_raw/
│   ├── iid/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── wavelength_blue/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── ...
├── images_srgb/
│   └── ... (同上结构)
└── images_fft_phy/
    └── ... (同上结构)
```

---

## 配置文件格式

### 新格式 (v4.0)

```yaml
dataset:
  domains:
    iid:
      train: 640
      val: 80
      test: 80
      policy: iid
    
    wavelength_blue:
      train: 80
      val: 10
      test: 10
      policy: ood
    
    # ... 其他domains

  domain_overrides:
    wavelength_blue:
      light:
        center_nm: {min_nm: 460.0, max_nm: 480.0}
      constraints:
        fringe_count_max: 20
```

---

## 支持的实验范式

### 1. Cross-Domain Evaluation

```python
# Train on domain A, test on domain B
train_data = load_split("wavelength_blue/train")
test_data = load_split("wavelength_red/test")
```

### 2. Domain Adaptation

```python
# Pre-train on source domain
train_source = load_split("iid/train")
# Fine-tune on target domain
train_target = load_split("wavelength_blue/train")
# Test on target domain
test_target = load_split("wavelength_blue/test")
```

### 3. Domain Generalization

```python
# Train on multiple domains
train_domains = [
    "iid/train",
    "wavelength_blue/train",
    "wavelength_red/train",
]
# Test on unseen domain
test_unseen = load_split("bandwidth_laser/test")
```

### 4. Few-Shot Learning

```python
# Use small train set from OOD domain
train_fewshot = load_split("bandwidth_laser/train")  # 只有80个样本
test = load_split("bandwidth_laser/test")
```

---

## 向后兼容性

代码仍然支持旧的 `named_splits` 格式，会自动转换为 domain 结构：

```yaml
# 旧格式 (v3) - 仍然支持
named_splits:
  train: 800
  val: 100
  test_iid: 200
  test_ood_wavelength_blue: 100
```

会自动转换为：
- `iid/train`, `iid/val`, `iid/test`
- `wavelength_blue/test` (train/val = 0)

---

## 使用示例

### 生成数据集

```bash
python generate_dataset.py --config configs/vis512_v4_publication_grade_mini.yaml
```

### 加载数据

```python
import json
from pathlib import Path

# 加载特定domain的train split
def load_domain_split(dataset_dir, domain, split_type):
    label_file = dataset_dir / "labels" / f"{domain}_{split_type}.jsonl"
    samples = []
    with open(label_file, 'r') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

# 示例：加载iid train
train_iid = load_domain_split(Path("out/vis512_v4_publication_mini"), "iid", "train")

# 示例：加载wavelength_blue test
test_blue = load_domain_split(Path("out/vis512_v4_publication_mini"), "wavelength_blue", "test")
```

---

## 优势

| 特性 | v3 (旧) | v4.0 (新) |
|------|---------|-----------|
| 每个domain的train/val/test | ❌ | ✅ |
| Cross-domain evaluation | ❌ | ✅ |
| Domain adaptation | ❌ | ✅ |
| Domain generalization | ❌ | ✅ |
| Few-shot learning | ❌ | ✅ |
| 灵活的split组合 | ❌ | ✅ |
| 符合顶刊标准 | ⚠️ | ✅ |

---

## 迁移指南

### 从 v3 迁移到 v4.0

1. **配置文件**：将 `named_splits` 改为 `domains` 结构
2. **代码**：更新数据加载逻辑，使用 `{domain}/{split_type}` 格式
3. **路径**：图像路径从 `images_srgb/train/` 变为 `images_srgb/iid/train/`

### 向后兼容

- 旧的 `named_splits` 配置仍然可以工作
- 会自动转换为 domain 结构
- 但建议迁移到新格式以获得完整功能

---

## 总结

v4.0 的 domain-based 结构完全符合顶刊 benchmark 标准，支持所有现代 CV 研究范式，为顶刊发表提供了坚实的基础。
