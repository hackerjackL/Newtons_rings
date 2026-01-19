# Sim-to-Real 数据与评估扩展方案

针对您提到的 Sim-to-Real 场景，我们需要在现有框架中引入对“真实数据”的一等公民支持。这意味着真实数据不仅是一个外挂的测试集，而是可以无缝集成到数据加载、推理和评估流程中的一部分。

## 1. 真实数据加载器扩展 (Dataset Loader Extension)
目前 `NewtonRingsDataset` 仅支持通过 `JSONL` 标签文件加载数据，且强依赖于 `sim_params`（仿真参数）。真实数据通常没有完美的 `sim_params`，只有图像文件和少量的标注（如 $R$ 值）。

### 1.1 新增 `RealWorldDataset` 支持
在 `baselines/common/dataset_utils.py` 中，修改 `NewtonRingsDataset` 以支持“真实模式”：
*   **混合模式**: 允许同时加载仿真数据（用于训练）和真实数据（用于测试）。
*   **元数据兼容**: 真实数据的 JSONL 可能缺少 `wavelength`、`refractive_index` 等物理参数。需要为这些字段提供合理的默认值（或标记为 `unknown`），防止数据加载崩溃。
*   **路径解析**: 真实数据可能不遵循 `runs/vis512...` 的目录结构，需支持绝对路径或独立的 `real_data_root`。

## 2. 评估系统适配 (Evaluation Adaptation)
目前 `evaluate.py` 假设所有样本都有完美的 Ground Truth (GT)。真实数据可能只有部分 GT（例如只有 $R$，没有中心点 $x_0, y_0$）。

### 2.1 弱标签评估支持
在 `benchmark/evaluate.py` 中：
*   **容错处理**: 如果 GT 中缺失某些字段（如中心坐标），在计算 `center_px_err` 时应跳过或标记为 `N/A`，而不是报错。
*   **Sim-to-Real 专项报告**: 在输出报告中增加 `real_world` 分组。如果样本标记为 `domain: real_world`，则单独统计其 MAPE 和误差分布。这对于分析 Domain Gap 至关重要。

## 3. 执行计划 (Action Plan)
1.  **修改 `dataset_utils.py`**:
    *   增加 `is_real` 标志。
    *   在 `_load_samples` 中增加对缺失物理参数的宽容处理。
2.  **修改 `evaluate.py`**:
    *   在 `GroundTruth` dataclass 中将字段设为 Optional。
    *   更新 `_evaluate_group` 以处理缺失的 GT 值。
3.  **创建真实数据示例**:
    *   编写一个脚本 `tools/create_real_dataset_index.py`，用于将您的真实图像文件夹扫描并生成符合格式的 `real_test.jsonl` 索引文件。

这将使您能够直接使用现有的 `run_dl.py` 和 `evaluate.py` 来处理真实数据，实现“训练在仿真，测试在真实”的闭环。
