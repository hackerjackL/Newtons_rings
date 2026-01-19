# 基线模型代码审计与重构方案 (Code Audit & Refactoring)

基于对 `baselines/` 目录的代码审查，发现大量**重复冗余**代码和**硬编码逻辑缺陷**。以下是针对“重复、不对、名存实亡”内容的详细清理方案。

## 1. 清理冗余代码 ("名存实亡"与"重复")
目前 `baselines/rgb/dl/` 目录下存在大量仅包含 5 行代码的“壳文件”，它们完全重复调用 `cnn_framework.py`。
*   **待删除文件**:
    *   `resnet18.py`, `resnet50.py`
    *   `efficientnet_b0.py`, `mobilenet_v3.py`
    *   `vit_b_16.py`, `swin_t.py`
    *   `pinn_standard.py`, `pinn_hard.py`
*   **替代方案**:
    *   统一使用 `cnn_framework.py` (建议重命名为 `train_dl.py`) 作为单一入口。
    *   通过命令行参数 `--model resnet50` 指定模型架构，无需单独脚本。

## 2. 修正逻辑缺陷 ("不对"的内容)
### 2.1 归一化参数硬编码 (Hardcoded Normalization)
*   **问题**: `baselines/common/dataset_utils.py` (L141) 和 `cnn_framework.py` (L75) 均**硬编码**了目标曲率半径范围 `(0.2, 1.0)`。
*   **后果**: 如果数据集配置 (`yaml`) 中的曲率范围变更为 `(0.5, 5.0)`，模型将学习到错误的标度，且评估指标 (MAPE) 将完全失效。
*   **修复**:
    *   修改 `NewtonRingsDataset` 以读取数据集元数据中的统计信息。
    *   将 `target_range` 作为参数从 Dataset 传递给 Trainer，确保训练与数据一致。

### 2.2 物理参数注入效率低下
*   **问题**: `PhysicsInformedModel` (dl_utils.py L38) 将标量物理参数（波长、折射率）扩展为全图通道 (`H x W`) 拼接到输入层。
*   **后果**: 极大浪费显存和计算资源，且对于卷积层来说，常数通道包含的信息量极低。
*   **优化**: 改为在全连接层 (FC Head) 处进行特征融合 (Late Fusion)，或使用 FiLM 层。

## 3. 执行计划
1.  **重构**: 创建统一入口脚本 `baselines/rgb/run_dl.py`。
2.  **修复**: 修改 `dataset_utils.py` 去除硬编码范围，改为动态计算或配置传入。
3.  **清理**: 删除上述 8 个冗余脚本文件。
