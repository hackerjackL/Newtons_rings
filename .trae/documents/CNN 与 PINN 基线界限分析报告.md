# 基线精简与重新定义方案

您的决策非常明智。鉴于目前的 PINN 实现（朴素的 Analysis-by-Synthesis）在抗噪性和理论深度上可能达不到顶刊对“PINN”一词的高期望，且容易引来审稿人对物理模型完备性的攻击，**彻底移除 PINN 分支，专注于扎实的 CNN 基线对比**是更稳妥的策略。

我们将把重点放在**数据驱动 (Data-Driven)** 与 **物理感知 (Physics-Aware)** 的对比上。

## 1. 重新定义基线 (Redefining Baselines)

我们将现有的 `run_dl.py` 拆解为两个逻辑清晰的实验组，不再使用 "PINN" 这个术语。

### Baseline A: Pure Vision (纯视觉模型)
*   **定义**: 仅依赖图像纹理信息进行回归。
*   **对应代码**: `run_dl.py` 参数 `--use_physics` **关闭**。
*   **科学假设**: 验证深度网络是否能仅从条纹的疏密程度推断曲率，而不依赖波长等先验知识。

### Baseline B: Physics-Aware Vision (物理感知视觉模型)
*   **定义**: 图像特征与显式物理参数（波长、折射率）的融合。
*   **对应代码**: `run_dl.py` 参数 `--use_physics` **开启**。
*   **科学假设**: 证明已知的实验参数（如光源波长）是解构干涉条纹歧义的关键信息。这在“测量学”中是合理的（已知测量条件）。

## 2. 清理计划 (Cleanup Plan)
为了避免混淆并净化代码库，我们将移除所有与 PINN 相关的半成品代码。

### 2.1 删除 PINN 相关文件
*   删除 `baselines/rgb/dl/pinn_framework.py`。
*   删除 `baselines/common/dl_utils.py` 中的 `HardConstraintModel` 类（如果它只被 PINN 使用）。

### 2.2 重构 `dl_utils.py` 和 `run_dl.py`
*   检查 `run_dl.py`，确保它不再引用 `pinn_framework`。
*   将 `PhysicsInformedModel` 重命名为更准确的 **`PhysicsConditionedModel`**（物理条件模型），以准确反映其原理（Concat 输入）。

## 3. 预期成果
*   **故事线更清晰**: 论文将聚焦于 "Can explicit physical parameters improve learning?" 而非陷入 "Is this a valid PINN?" 的争论。
*   **代码库更专业**: 移除了实验性质的、容易被攻击的代码，留下的都是经过验证的扎实基线。

这个方案既保留了物理信息的价值（Baseline B），又规避了 PINN 的理论风险。
