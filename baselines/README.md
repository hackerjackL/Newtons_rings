# Newton's Rings Baselines

This directory contains the source code for the benchmark algorithms.

**Note:** For detailed instructions on how to run these baselines, please refer to the main documentation at [**`../docs/benchmark.md`**](../docs/benchmark.md).

## Structure

*   **`methods/`**:
    *   **`classical/`**: Training-free methods (e.g., Template Matching).
    *   **`ml/`**: Machine Learning methods (HOG/LBP + XGBoost/RF).
    *   **`dl/`**: Deep Learning methods (ResNet, ViT).
*   **`common/`**: Shared utilities (Dataset loading, Metrics, Loss functions).
*   **`run_baseline.py`**: The unified entry point for running all baselines.

## Quick Usage

Do not run scripts inside `methods/` directly. Always use the `run_baseline.py` wrapper from the project root or this directory.

```bash
# Example: Run Template Matching
python run_baseline.py --method classical --data_root ../runs/vis512_final_benchmark
```
