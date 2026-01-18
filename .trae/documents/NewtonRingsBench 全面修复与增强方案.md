# NewtonRingsBench 全面修复与增强方案

本方案旨在系统性解决现有 Baseline 代码与数据生成流水线中存在的硬编码、物理模型不一致、潜在 Bug 及验证缺失问题。方案分为三个阶段，优先保证 Baseline 的正确性与鲁棒性，随后提升 DL/PINN 模型的物理一致性，最后完善数据生成管线的严谨性。

## Phase 1: Baseline 基础架构与经典算法重构 (Baseline Robustness)
**目标**：消除硬编码，使 Baseline 能适应不同分辨率、像素尺寸和物理配置的数据集。

1.  **重构 `dataset_utils.py` / `NewtonRingsDataset`**
    *   **动态几何参数**：移除 `center_x/y` 的 `256.0` 硬编码。改为从 label 的 `sim_params` 中读取 `image_width`/`image_height` (如果存在) 或 `center_dx_px`/`center_dy_px` 结合配置动态计算。
    *   **统一 Pixel Size**：优先读取 `sim_params.pixel_size_m`。移除 `5e-6` 的静默默认值，若元数据缺失则抛出异常，防止物理计算由于默认值而产生静默错误。
    *   **动态 Target 归一化**：增加 `target_range` 参数（支持从 config 读取），替代固定的 `[0.2, 1.0]` 归一化范围，适应不同难度设置。
    *   **RAW 路径健壮性**：优化 RAW 模式加载逻辑。当 `sim_params` 中不包含 RAW track 时，提供明确的 Warning 或 Strict 模式报错，而不是静默跳过导致测试集数量不匹配。

2.  **修复经典算法 (`radial_profile`, `threshold_area`)**
    *   **`radial_profile.py`**：修改 `estimate_batch` 接口，使其依赖 Dataset 返回的真实 `centers_xy` 和 `pixel_sizes`，而非在类初始化时或方法内部进行硬编码假设。
    *   **`threshold_area.py`**：将面积阈值 `[100, 150000]` 改为基于 `pixel_size` 的物理面积阈值（平方米），或者在运行时根据图像分辨率自适应计算像素阈值，确保在 1024x1024 或其他分辨率下算法依然有效。

## Phase 2: 深度学习与 PINN 框架修正 (DL & PINN Fixes)
**目标**：修复模型构建 Bug，对齐物理 Loss，统一评测指标。

1.  **修复 `dl_utils.py` 与 `cnn_framework.py`**
    *   **接口修复**：修正 `create_model` 接口，确保 `PhysicsInformedModel` 正确接收并传递 `physics_dim` 参数。
    *   **物理特征扩展**：在 `PhysicsInformedModel` 中增加对 `sim_params` 中 `center_offset` 等关键几何信息的支持（扩展 Physics Map 通道），不仅限于波长和折射率，从而支持 T2 (Center) / T3 (Ring Radii) 等任务的扩展。

2.  **重写 PINN 物理 Loss (`pinn_utils.py`)**
    *   **模型对齐**：废弃当前的 `sin^2` 简易模型。实现一个更接近 `simulator_torch.py` 的物理 Loss，考虑 `broadband` 积分（或其高斯近似）和 `pixel_size`。
    *   **Loss 激活**：确保 `PhysicsLoss` 在 `run_pinn_baseline` 中被正确实例化、调用，并真正参与反向传播（解决当前 `pass` 和返回 0 的问题）。

3.  **统一指标计算 (`metrics.py`)**
    *   **主指标对齐**：引入 `Relative Error` (RE) 作为主指标，与 Benchmark 官方 `evaluate.py` 保持一致。
    *   **辅助指标**：保留 R2/MAE 作为辅助指标，但在报告打印时明确区分主次指标。

4.  **增强预处理鲁棒性 (`ml_utils.py`)**
    *   **Bayer 处理**：改进 `preprocess_gray`，增加对不同 Bayer 模式（RGGB/BGGR等）的检测与自适应处理，或者直接使用 `cv2.demosaicing` 作为选项，避免简单的 2x2 mean 造成混叠或伪影。

## Phase 3: 数据生成流水线一致性与验证增强 (Pipeline Integrity)
**目标**：确保生成的物理一致性，消除随机性歧义，完善验证机制。

1.  **增强 `verify_generated_dataset.py`**
    *   **物理自洽性检查**：增加逻辑，读取 label 中的 `curvature_radius_m` 和 `ring_radii_px`，利用物理公式 `r^2 = m*R*lambda/n` 反算验证其一致性（在一定数值容差内）。
    *   **FOV 验证**：检查 label 中的 `rings_in_fov` 列表，验证其中的半径是否真的落在配置指定的 `r_px_min` 和 `r_px_max` 范围内。
    *   **字段完整性**：增加对 `domains` 和 `obs_meta` 关键字段（如 `light.family_id`, `cam.sensor`）的非空检查。

2.  **解决随机性与约束偏差 (`constraints.py` & Generator)**
    *   **随机性对齐**：在 `generate_dataset_torch.py` 的 Batch 模式下，优化 Seed 处理。尝试在 Batch 循环内为每个样本手动设置 Generator 状态（如果性能允许），或者在文档中明确 Batch 生成模式下噪声与单样本生成的差异（Trade-off）。
    *   **约束逻辑解耦**：将 `rings_in_fov` 的计算逻辑抽取为 `ring_radii.py` 中的公共函数，供 `constraints.py` (生成时) 和 `label_builder.py` (标注时) 共同调用，确保定义绝对一致，避免两处逻辑漂移。

3.  **完善 `label_builder.py`**
    *   **Domain 标签优化**：优化 `domains_from_sim_params` 中 `family_id` 的推断逻辑，增加更严格的字符串匹配或黑名单机制，避免将包含 "white" 的自定义 ID 误判为 "led_white" 等。
