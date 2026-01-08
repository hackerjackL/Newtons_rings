# 牛顿环高性能仿真 (Torch版) - 服务器部署与测试指南

这份文档是留给服务器端的 AI 助手或操作员的，用于指导在 Linux 服务器上部署、运行和验证高性能仿真代码。

## 1. 环境准备 (Environment Setup)

请在服务器上执行以下步骤，确保环境满足运行要求。

### 1.1 系统要求
*   **OS**: Ubuntu 20.04/22.04 (推荐) 或其他主流 Linux 发行版
*   **GPU**: NVIDIA GPU (显存 >= 8GB 推荐)
*   **Driver**: NVIDIA Driver >= 535
*   **CUDA**: CUDA Toolkit 12.1+

### 1.2 安装依赖
```bash
# 1. 创建并激活虚拟环境 (推荐 Python 3.10+)
conda create -n newton_rings python=3.10 -y
conda activate newton_rings

# 2. 安装 PyTorch (带 CUDA 支持)
# 注意：请根据服务器实际 CUDA 版本调整，以下为 CUDA 12.1 示例
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. 安装项目依赖
# 假设你已经 clone 了代码仓库
cd /path/to/Newton_rings
pip install -r requirements.txt
```

## 2. 性能测试与验证 (Validation)

在开始大规模生成之前，请务必运行以下命令以验证环境和代码的正确性。

### 2.1 运行闭环一致性测试
这个脚本会对比 CPU 和 GPU 的输出，验证物理公式和可测性指标是否一致。

```bash
# 运行一致性检查 (会自动生成小批量数据进行对比)
python tests/test_batch_consistency.py
```

**预期输出**:
*   控制台应显示 `PASS`。
*   `mae_mean` (平均绝对误差) 应在 2.0 左右（由于随机噪声差异，非零是正常的）。
*   `diff_mean_avg` (均值差异) 应 < 0.1。

### 2.2 运行性能基准测试 (Smoke Test)
测试 GPU 是否正常加速。

```bash
# 仅生成少量数据以测试速度
python generate_dataset_torch.py \
    --config configs/vis512_publication_grade_mini.yaml \
    --output_dir runs/benchmark_test \
    --micro_batch 8 \
    --device cuda:0 \
    --compile
```

**观察点**:
*   查看进度条的 `it/s` (迭代/秒)。
*   在 RTX 3090/4090 级别显卡上，速度应显著快于 CPU 版本 (通常 >1000 FPS 当量)。

## 3. 大规模数据生成 (Production Run)

确认测试通过后，使用以下命令进行全量数据生成。

```bash
# 示例：生成标准数据集
# --micro_batch: 根据显存大小调整。
#    - 8GB VRAM -> 4
#    - 24GB VRAM -> 16 或 32
# --compile: 启用 JIT 编译加速 (推荐开启)

python generate_dataset_torch.py \
    --config configs/vis512_publication_grade.yaml \
    --output_dir /data/datasets/newton_rings_v4 \
    --micro_batch 16 \
    --device cuda:0 \
    --compile
```

## 4. 常见问题排查 (Troubleshooting)

*   **CUDA Out of Memory**: 减小 `--micro_batch` (例如改为 4 或 2)。
*   **JIT 编译慢**: 第一次运行时 `torch.compile` 需要几分钟预热，这是正常的。
*   **Driver 报错**: 确保 `nvidia-smi` 能正确显示显卡信息。

---
*文档生成时间: 2026-01-08*
