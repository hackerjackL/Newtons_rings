from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

try:
    from scipy.stats import qmc
except Exception:  # pragma: no cover
    qmc = None


@dataclass(frozen=True)
class RangeF:
    min: float
    max: float

    def sample(self, u: np.ndarray) -> np.ndarray:
        return self.min + (self.max - self.min) * u


def _flatten_ranges(param_cfg: Dict) -> Tuple[Dict[str, RangeF], Dict[str, Dict]]:
    """
    将 YAML 里的 params 递归摊平成 key->RangeF（仅处理 min/max 结构），其余结构返回到 meta。
    例如 illumination_gradient.gx.min/max -> key="illumination_gradient.gx"
    """
    ranges: Dict[str, RangeF] = {}
    meta: Dict[str, Dict] = {}

    def rec(prefix: str, node: Dict):
        # occlusion 是结构化/整数参数块：保留为 meta，但不进入连续采样
        if prefix == "occlusion":
            meta[prefix] = node
            return
        if prefix.startswith("occlusion."):
            return
        if isinstance(node, dict) and "min" in node and "max" in node and len(node.keys()) == 2:
            ranges[prefix] = RangeF(float(node["min"]), float(node["max"]))
            return
        if isinstance(node, dict):
            # 非 min/max 的 dict 直接记录为 meta（如 occlusion 的 probability / num_blobs 等）
            if prefix and ("min" not in node or "max" not in node):
                meta[prefix] = node
            for k, v in node.items():
                if isinstance(v, dict):
                    rec(f"{prefix}.{k}" if prefix else k, v)

    rec("", param_cfg)
    return ranges, meta


def sample_params(
    n: int,
    method: str,
    seed: int,
    param_cfg: Dict,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:
    """
    返回：
    - flat_params: key -> shape(n,) array
    - meta: 其他非连续范围的参数结构（如 occlusion probability）
    """
    ranges, meta = _flatten_ranges(param_cfg)
    keys = sorted(ranges.keys())
    d = len(keys)
    if d == 0:
        raise ValueError("params 中未找到任何 {min,max} 范围字段。")

    rng = np.random.default_rng(seed)

    if method.lower() == "sobol":
        if qmc is None:
            raise RuntimeError("选择了 sampling.method=sobol，但 scipy.stats.qmc 不可用。请安装 SciPy。")
        # Sobol 的平衡性质要求 n=2^m。这里自动生成到下一个 2^m，再截断到 n，既稳又无警告。
        engine = qmc.Sobol(d=d, scramble=True, seed=seed)
        m = int(np.ceil(np.log2(max(n, 1))))
        u_full = engine.random_base2(m=m)
        u = u_full[:n]
    elif method.lower() == "random":
        u = rng.random(size=(n, d))
    else:
        raise ValueError(f"未知 sampling.method={method}（支持 sobol | random）。")

    flat_params: Dict[str, np.ndarray] = {}
    for j, k in enumerate(keys):
        flat_params[k] = ranges[k].sample(u[:, j]).astype(np.float64)

    return flat_params, meta


