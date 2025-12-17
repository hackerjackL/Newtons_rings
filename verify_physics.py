from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _fit_r2_m(rings: List[Dict]) -> Tuple[float, float]:
    """
    输入：[{m:int, r_px:float}, ...]
    输出：slope, r2_score；其中拟合 r^2 = slope*m + intercept
    """
    m = np.array([int(x["m"]) for x in rings], dtype=np.float64)
    r = np.array([float(x["r_px"]) for x in rings], dtype=np.float64)
    y = r * r
    A = np.vstack([m, np.ones_like(m)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    y_hat = slope * m + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2) + 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    return float(slope), float(r2)


def _fit_r2_k(r_px: np.ndarray) -> Tuple[float, float]:
    """
    用“检测到的环序号 k=1..K”拟合 r^2 = slope*k + intercept。
    说明：由于相位偏置可能引入常数项（对应 m 的整体平移），但 slope 不受影响，可用于反推 R。
    """
    k = np.arange(1, len(r_px) + 1, dtype=np.float64)
    y = (r_px.astype(np.float64) ** 2)
    A = np.vstack([k, np.ones_like(k)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    y_hat = slope * k + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2) + 1e-12)
    r2 = 1.0 - ss_res / ss_tot
    return float(slope), float(r2)


def _radial_profile(img01: np.ndarray, cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    返回：
    - r_px: 0..max_r 的半径索引（整数）
    - prof: 每个半径 bin 的环向平均强度
    """
    h, w = img01.shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    bin_idx = rr.astype(np.int32).ravel()

    # 最大半径：到四边的最小距离
    max_r = int(min(cx, cy, (w - 1) - cx, (h - 1) - cy))
    max_r = max(1, max_r)
    valid = bin_idx <= max_r
    bin_idx = bin_idx[valid]

    vals = img01.ravel()[valid]
    s = np.bincount(bin_idx, weights=vals, minlength=max_r + 1)
    c = np.bincount(bin_idx, minlength=max_r + 1)
    prof = s / np.maximum(c, 1)
    r_px = np.arange(len(prof), dtype=np.int32)
    return r_px, prof.astype(np.float64)


def _detect_ring_radii_from_image(
    img_uint: np.ndarray,
    cx: float,
    cy: float,
    r_min: int,
    r_max: int,
    smooth_sigma: float,
    bg_sigma: float,
    prominence: float,
    peak_distance: int,
) -> np.ndarray:
    """
    从图像做径向平均，检测暗纹（profile minima）的半径位置（单位：像素）。
    """
    if img_uint.dtype == np.uint16:
        img01 = img_uint.astype(np.float64) / 65535.0
    else:
        img01 = img_uint.astype(np.float64) / 255.0

    r_px, prof = _radial_profile(img01, cx=cx, cy=cy)
    r_max = min(int(r_max), int(r_px[-1]))
    r_min = max(0, int(r_min))
    if r_max <= r_min + 5:
        return np.array([], dtype=np.float64)

    prof_roi = prof[: r_max + 1]
    # 去除低频照明/暗角
    bg = gaussian_filter1d(prof_roi, sigma=float(bg_sigma), mode="nearest")
    d = prof_roi - bg
    d = gaussian_filter1d(d, sigma=float(smooth_sigma), mode="nearest")

    # 找暗纹：对 -d 找峰
    roi = d[r_min : r_max + 1]
    # 白光/低对比度时，std 可能很小；这里把下限放到 0.002，避免“全找不到”
    prom = float(prominence) if prominence > 0 else float(max(0.002, 0.50 * np.std(roi)))
    dist = int(max(1, peak_distance))
    # 同时尝试“暗纹( minima )”与“亮纹( maxima )”，取峰数更多的那一组，保证一致性
    peaks_min, _ = find_peaks(-roi, prominence=prom, distance=dist)
    peaks_max, _ = find_peaks(roi, prominence=prom, distance=dist)
    peaks = peaks_min if len(peaks_min) >= len(peaks_max) else peaks_max
    if len(peaks) == 0:
        return np.array([], dtype=np.float64)

    radii = peaks.astype(np.float64) + float(r_min)
    return radii


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=str, required=True, help="labels/*.jsonl 路径")
    ap.add_argument("--mode", type=str, default="image", choices=["image", "analytic"], help="image: 从PNG检测环；analytic: 用标签解析式(自证)")
    ap.add_argument("--max_items", type=int, default=500, help="最多检查多少条样本（加速用）")
    ap.add_argument("--m_max", type=int, default=30, help="使用到的环序号上限（需与生成时一致）")
    ap.add_argument("--r_min", type=int, default=12, help="径向检测起始半径(px)，避免中心异常影响")
    ap.add_argument("--r_max", type=int, default=250, help="径向检测最大半径(px)")
    ap.add_argument("--smooth_sigma", type=float, default=1.5, help="径向曲线平滑 sigma(px)")
    ap.add_argument("--bg_sigma", type=float, default=35.0, help="径向背景去除 sigma(px)")
    ap.add_argument("--prominence", type=float, default=0.0, help="find_peaks prominence（0 表示自适应）")
    ap.add_argument("--peak_distance", type=int, default=3, help="相邻环最小间距(px)，抑制噪声假峰")
    ap.add_argument("--k_fit", type=int, default=20, help="用前 K 条检测到的环拟合反推 R")
    args = ap.parse_args()

    labels_path = Path(args.labels)
    items = []
    for i, obj in enumerate(_iter_jsonl(labels_path)):
        items.append(obj)
        if len(items) >= int(args.max_items):
            break

    if not items:
        raise SystemExit("labels 文件为空。")

    r2_list = []
    rel_err_list = []
    ring_count_list = []

    dataset_root = labels_path.parent.parent  # out_dir/

    for obj in items:
        sp = obj["sim_params"]
        lam = float(sp["wavelength_m"])
        R_true = float(sp["curvature_radius_m"])
        n = float(sp["refractive_index"])
        pixel_size_m = float(sp.get("pixel_size_m", np.nan))

        if args.mode == "analytic":
            rr = obj["ring_radii_px"]
            rings = rr["rings"][: int(args.m_max)]
            slope_px2, r2 = _fit_r2_m(rings)
        else:
            # 从图像检测环
            img_rel = Path(obj["image"])
            img_path = (dataset_root / img_rel).resolve()
            if not img_path.exists():
                print(f"[Warn] 找不到图像：{img_path}", file=sys.stderr)
                continue

            img = np.array(Image.open(img_path))
            h, w = img.shape[:2]
            cx = (w - 1) / 2.0 + float(sp.get("center_dx_px", 0.0))
            cy = (h - 1) / 2.0 + float(sp.get("center_dy_px", 0.0))

            radii = _detect_ring_radii_from_image(
                img_uint=img,
                cx=cx,
                cy=cy,
                r_min=int(args.r_min),
                r_max=int(args.r_max),
                smooth_sigma=float(args.smooth_sigma),
                bg_sigma=float(args.bg_sigma),
                prominence=float(args.prominence),
                peak_distance=int(args.peak_distance),
            )
            ring_count_list.append(int(len(radii)))
            if len(radii) < 5:
                # 太少就不做拟合（通常是不可见样本或参数异常）
                continue
            radii_fit = radii[: int(min(len(radii), int(args.k_fit)))]
            slope_px2, r2 = _fit_r2_k(radii_fit)

        if not np.isfinite(pixel_size_m) or pixel_size_m <= 0:
            print("[Warn] 缺少 pixel_size_m，跳过 R 误差统计，仅报告 R^2。", file=sys.stderr)
            r2_list.append(r2)
            continue

        slope_m2 = slope_px2 * (pixel_size_m**2)
        R_est = slope_m2 * n / max(lam, 1e-12)
        rel_err = abs(R_est - R_true) / max(R_true, 1e-12)

        r2_list.append(r2)
        rel_err_list.append(rel_err)

    r2_arr = np.array(r2_list, dtype=np.float64)
    print(f"[PhysicsCheck] mode={args.mode}  used={len(r2_arr)}/{len(items)}  r2_mean={r2_arr.mean():.6f}  r2_min={r2_arr.min():.6f}")
    if rel_err_list:
        e = np.array(rel_err_list, dtype=np.float64)
        print(f"[PhysicsCheck] R_rel_err: mean={e.mean():.6e}  p95={np.quantile(e, 0.95):.6e}  max={e.max():.6e}")
    else:
        print("[PhysicsCheck] 未能计算 R 相对误差（缺少 pixel_size_m）。建议在标签里记录 pixel_size_m。")

    if args.mode == "image" and ring_count_list:
        rc = np.array(ring_count_list, dtype=np.int32)
        print(
            f"[FringeCount] items={len(rc)}  mean={rc.mean():.2f}  p10={np.quantile(rc,0.10):.0f}  p50={np.quantile(rc,0.50):.0f}  p90={np.quantile(rc,0.90):.0f}  min={rc.min()} max={rc.max()}"
        )


if __name__ == "__main__":
    main()


