from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import yaml
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# 允许“无需安装包”直接运行：把 src/ 加入 sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from newton_rings.io_utils import append_jsonl, dump_yaml, ensure_dir, save_png_uint  # noqa: E402
from newton_rings.sampling import sample_params  # noqa: E402
from newton_rings.simulator import ImageSpec, NewtonRingsSimulator  # noqa: E402


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _merge_cfg(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_cfg(out[k], v)
        else:
            out[k] = v
    return out


def _get_split_policy(cfg: Dict[str, Any], split: str) -> str:
    """
    支持两种写法：
    - dataset.split_policy: "iid" | "ood"
    - dataset.split_policy: {train: iid, val: ood, test: ood}
    """
    pol = cfg.get("dataset", {}).get("split_policy", "iid")
    if isinstance(pol, dict):
        return str(pol.get(split, pol.get("default", "iid"))).lower()
    return str(pol).lower()


def _effective_params_cfg(cfg: Dict[str, Any], split: str) -> Dict[str, Any]:
    """
    根据 split_policy 决定是否叠加 ood_overrides。
    """
    base_params = cfg.get("params", {}) or {}
    if _get_split_policy(cfg, split) == "ood":
        return _merge_cfg(base_params, cfg.get("ood_overrides", {}) or {})
    return base_params


def _group_splits_by_policy(cfg: Dict[str, Any], splits: Iterable[str]) -> Dict[str, List[str]]:
    """
    返回 policy -> [splits]
    e.g. {"iid":["train"], "ood":["val","test"]}
    """
    out: Dict[str, List[str]] = {}
    for sp in splits:
        pol = _get_split_policy(cfg, sp)
        out.setdefault(pol, []).append(sp)
    return out


def _unflatten(flat: Dict[str, float]) -> Dict[str, Any]:
    """
    将 "a.b.c":x 还原为 dict 嵌套，便于标签写入结构化参数。
    """
    out: Dict[str, Any] = {}
    for k, v in flat.items():
        node = out
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = float(v)
    return out


def _build_sample_params(
    flat_sample: Dict[str, float],
    meta: Dict[str, Any],
    img_h: int,
    img_w: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    把采样到的扁平参数转成 simulator 需要的字段命名。
    """
    p = dict(flat_sample)

    # 中心偏移（像素）
    max_abs = float(meta.get("center_offset_px", {}).get("max_abs", 0.0))
    dx = float(rng.uniform(-max_abs, max_abs)) if max_abs > 0 else 0.0
    dy = float(rng.uniform(-max_abs, max_abs)) if max_abs > 0 else 0.0

    # occlusion meta
    occ = meta.get("occlusion", {})
    occ_prob = float(occ.get("probability", 0.0))
    num_blobs = occ.get("num_blobs", {})
    radius_px = occ.get("radius_px", {})

    # 重命名：与 simulator.py 一致
    light_cfg = meta.get("_cfg_light", {}) or {}
    light_mode = str(light_cfg.get("mode", "narrowband")).lower()

    # 参考波长（单色/窄带为真实λ；白光为中心λ）
    if light_mode in ("monochrome", "mono"):
        lam_ref = float(light_cfg.get("monochrome", {}).get("wavelength_m", p.get("wavelength_m", 5.5e-7)))
    elif light_mode in ("white", "white_spectrum", "broadband"):
        # 白光：中心λ与带宽可采样（若不存在则给默认值）
        lam_ref = float(p.get("white_center_wavelength_m", p.get("wavelength_m", 5.5e-7)))
    else:
        lam_ref = float(p.get("wavelength_m", 5.5e-7))

    params = {
        "light_mode": light_mode,
        "wavelength_m": lam_ref,
        "refractive_index": p["refractive_index"],
        "curvature_radius_m": p["curvature_radius_m"],
        "t0_m": p["t0_m"],
        "phase_offset_rad": p["phase_offset_rad"],
        "visibility": p["visibility"],
        "intensity_base": p.get("intensity_base", 0.0),
        "intensity_contrast": p.get("intensity_contrast", 1.0),
        "illumination_gx": p.get("illumination_gradient.gx", 0.0),
        "illumination_gy": p.get("illumination_gradient.gy", 0.0),
        "illumination_radial": p.get("illumination_gradient.radial", 0.0),
        "vignetting_strength": p.get("vignetting_strength", 0.0),
        "blur_sigma_px": p.get("blur_sigma_px", 0.0),
        "center_dx_px": dx,
        "center_dy_px": dy,
        "photons_per_pixel": p.get("photons_per_pixel", 1000.0),
        "read_noise_e": p.get("read_noise_e", 0.0),
        "dark_offset": p.get("dark_offset", 0.0),
        "saturation_level": p.get("saturation_level", 1.0),
        "occlusion_probability": occ_prob,
        "occlusion_num_blobs_min": int(num_blobs.get("min", 0)),
        "occlusion_num_blobs_max": int(num_blobs.get("max", 0)),
        "occlusion_radius_px_min": int(radius_px.get("min", 0)),
        "occlusion_radius_px_max": int(radius_px.get("max", 0)),
        "pixel_size_m": float(meta.get("image", {}).get("pixel_size_m", np.nan)),
        # 方便标签记录
        "image_height": int(img_h),
        "image_width": int(img_w),
    }

    # 白光谱参数（用于可复现谱积分）
    if light_mode in ("white", "white_spectrum", "broadband"):
        white_cfg = light_cfg.get("white", {}) or {}
        params["white_center_wavelength_m"] = float(p.get("white_center_wavelength_m", lam_ref))
        params["white_fwhm_m"] = float(p.get("white_fwhm_m", white_cfg.get("fwhm_m", 2.0e-7)))
        params["white_num_samples"] = int(white_cfg.get("num_wavelength_samples", 21))

    cam = meta.get("_cfg_camera", {})  # 通过 meta 注入
    if isinstance(cam, dict) and cam:
        params["auto_exposure"] = bool(cam.get("auto_exposure", False))
        params["target_mean"] = float(cam.get("target_mean", 0.45))
        params["max_gain"] = float(cam.get("max_gain", 8.0))
    return params


def _compute_ring_radii_px(params: Dict[str, Any], pixel_size_m: float, m_max: int = 30) -> Dict[str, Any]:
    """
    解析式 ring 半径（用于论文/验证/监督的可选标签）：
    r_m^2 = (m * λ * R) / n  => r_m = sqrt(m * λ * R / n)
    """
    # 白光时用中心λ作为解析参考（用于“可见性约束/标签”，不是严格白光解析式）
    lam = float(params.get("white_center_wavelength_m", params["wavelength_m"]))
    R = float(params["curvature_radius_m"])
    n = float(params["refractive_index"])
    out = []
    for m in range(1, m_max + 1):
        rm_m = np.sqrt((m * lam * R) / max(n, 1e-12))
        rm_px = float(rm_m / max(pixel_size_m, 1e-12))
        out.append({"m": m, "r_px": rm_px})
    return {"model": "r2 = (m*lambda*R)/n", "m_max": int(m_max), "rings": out}


def _render_one_sample(
    task: Dict[str, Any],
) -> Dict[str, Any]:
    """
    子进程/主进程通用：渲染一张图并返回 label dict。
    task 中包含：
      - out_dir, split, local_index, seed
      - image_spec dict
      - cfg dict（constraints/camera/light 等）
      - params_cfg dict（本 split policy 的 params 配置）
      - flat_sample dict（连续参数）
      - meta dict（离散结构化参数，如 occlusion/center_offset）
      - layer, save_maps
    """
    out_dir = Path(task["out_dir"])
    split = str(task["split"])
    i = int(task["local_index"])
    sample_seed = int(task["seed"])
    layer = str(task["layer"]).upper()
    save_maps = bool(task["save_maps"])

    img_cfg = task["image_spec"]
    image = ImageSpec(
        height=int(img_cfg["height"]),
        width=int(img_cfg["width"]),
        pixel_size_m=float(img_cfg["pixel_size_m"]),
        bit_depth=int(img_cfg.get("bit_depth", 8)),
        gamma=float(img_cfg.get("gamma", 1.0)),
    )
    sim = NewtonRingsSimulator(image=image)

    rng = np.random.default_rng(sample_seed)
    flat_sample = dict(task["flat_sample"])
    meta = dict(task["meta"])
    sim_params = _build_sample_params(flat_sample, meta, image.height, image.width, rng)

    _enforce_constraints(
        flat_sample=flat_sample,
        sim_params=sim_params,
        meta=meta,
        cfg=task["cfg"],
        params_cfg=task["params_cfg"],
        rng=rng,
        pixel_size_m=image.pixel_size_m,
    )

    img_uint, maps = sim.render(sim_params, rng=rng, layer=layer, return_maps=save_maps)

    rel_img = Path("images") / split / f"{i:06d}.png"
    save_png_uint(img_uint, out_dir / rel_img)

    label = {
        "split": split,
        "index": int(i),
        "seed": int(sample_seed),
        "image": str(rel_img).replace("\\", "/"),
        "layer": layer,
        "params_flat": flat_sample,
        "params": _unflatten(flat_sample),
        "sim_params": sim_params,
        "ring_radii_px": _compute_ring_radii_px(sim_params, pixel_size_m=image.pixel_size_m, m_max=30),
    }

    if save_maps:
        maps_dir = out_dir / "maps" / split
        ensure_dir(maps_dir)
        np.save(out_dir / maps_dir / f"{i:06d}_t.npy", maps["t_m"])
        np.save(out_dir / maps_dir / f"{i:06d}_phi.npy", maps["phi_rad"])
        np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal01"])

    return label


def _count_rings_in_fov(
    sim_params: Dict[str, Any],
    pixel_size_m: float,
    r_px_min: float,
    r_px_max: float,
    m_max: int,
) -> int:
    rr = _compute_ring_radii_px(sim_params, pixel_size_m=pixel_size_m, m_max=m_max)
    rings = rr["rings"]
    c = 0
    for x in rings:
        rpx = float(x["r_px"])
        if r_px_min <= rpx <= r_px_max:
            c += 1
    return int(c)


def _enforce_constraints(
    flat_sample: Dict[str, float],
    sim_params: Dict[str, Any],
    meta: Dict[str, Any],
    cfg: Dict[str, Any],
    params_cfg: Dict[str, Any],
    rng: np.random.Generator,
    pixel_size_m: float,
) -> None:
    cons = cfg.get("constraints", {}) or {}
    if not bool(cons.get("enforce_rings_in_fov", False)):
        return

    strategy = str(cons.get("strategy", "resample_R")).lower()
    if strategy not in ("resample_r", "resample_all"):
        strategy = "resample_r"

    r_px_min = float(cons.get("r_px_min", 15.0))
    r_px_max = float(cons.get("r_px_max", 0.48 * min(sim_params["image_height"], sim_params["image_width"])))
    m_max = int(cons.get("m_max", 40))
    min_rings = int(cons.get("min_rings", 6))
    max_tries = int(cons.get("max_tries", 50))

    # 从 YAML 的 R 范围取值
    R_min = float(params_cfg["curvature_radius_m"]["min"])
    R_max = float(params_cfg["curvature_radius_m"]["max"])

    # fringe count 约束：N ≈ n * r_max^2 / (lambda * R)
    enforce_fc = bool(cons.get("enforce_fringe_count", False))
    fc_min = float(cons.get("fringe_count_min", 10))
    fc_max = float(cons.get("fringe_count_max", 120))
    lam = float(sim_params.get("white_center_wavelength_m", sim_params["wavelength_m"]))
    n = float(sim_params["refractive_index"])
    r_m_max = float(r_px_max) * float(pixel_size_m)

    for _ in range(max_tries):
        ok = _count_rings_in_fov(sim_params, pixel_size_m, r_px_min, r_px_max, m_max) >= min_rings
        if enforce_fc:
            R_now = float(sim_params["curvature_radius_m"])
            fringe_count = (n * (r_m_max**2)) / (max(lam, 1e-12) * max(R_now, 1e-12))
            ok = ok and (fc_min <= fringe_count <= fc_max)
        if ok:
            return

        if strategy == "resample_all":
            # 当前版本只实现 resample_R；resample_all 可后续扩展为重采 flat_sample
            pass

        # 重采样 R（保持其它参数不变），保证视场内有足够环纹
        R_new = float(rng.uniform(R_min, R_max))
        flat_sample["curvature_radius_m"] = R_new
        sim_params["curvature_radius_m"] = R_new

    # 若仍失败：最后一次保持现状，但输出的图像可能环纹不足
    # （默认范围已收窄，一般不会到这里）


def generate_split(
    split: str,
    n: int,
    cfg: Dict[str, Any],
    out_dir: Path,
    seed_offset: int,
) -> None:
    img_cfg = cfg["image"]
    image = ImageSpec(
        height=int(img_cfg["height"]),
        width=int(img_cfg["width"]),
        pixel_size_m=float(img_cfg["pixel_size_m"]),
        bit_depth=int(img_cfg.get("bit_depth", 8)),
        gamma=float(img_cfg.get("gamma", 1.0)),
    )
    sim = NewtonRingsSimulator(image=image)

    layer = str(cfg["dataset"].get("save_layer", "L2")).upper()
    save_maps = bool(cfg["dataset"].get("save_gt_maps", False))

    sampling_method = str(cfg["sampling"].get("method", "sobol"))

    params_cfg = _effective_params_cfg(cfg, split)
    flat_params, meta = sample_params(
        n=n,
        method=sampling_method,
        seed=int(cfg["seed"]) + int(seed_offset),
        param_cfg=params_cfg,
    )
    # image.* 不在 params 里，补进 meta，方便写入 sim_params 与 verify
    meta = dict(meta)
    meta["image"] = {"pixel_size_m": float(image.pixel_size_m)}
    meta["_cfg_camera"] = cfg.get("camera", {}) or {}
    meta["_cfg_light"] = cfg.get("light", {}) or {}

    images_dir = ensure_dir(out_dir / "images" / split)
    labels_path = out_dir / "labels" / f"{split}.jsonl"
    maps_dir = out_dir / "maps" / split
    if save_maps:
        ensure_dir(maps_dir)

    # 每样本独立 seed：确保可复现且允许并行化/重跑单样本
    base_rng = np.random.default_rng(int(cfg["seed"]) + 99991 + int(seed_offset))
    per_sample_seeds = base_rng.integers(0, 2**31 - 1, size=n, dtype=np.int64)

    for i in tqdm(range(n), desc=f"generate:{split}", ncols=100):
        sample_seed = int(per_sample_seeds[i])
        rng = np.random.default_rng(sample_seed)

        flat_sample = {k: float(v[i]) for k, v in flat_params.items()}
        sim_params = _build_sample_params(flat_sample, meta, image.height, image.width, rng)

        # 关键：保证“可见牛顿环”，避免出现近似常量灰度场
        _enforce_constraints(
            flat_sample=flat_sample,
            sim_params=sim_params,
            meta=meta,
            cfg=cfg,
            params_cfg=params_cfg,
            rng=rng,
            pixel_size_m=image.pixel_size_m,
        )

        img_uint, maps = sim.render(sim_params, rng=rng, layer=layer, return_maps=save_maps)

        rel_img = Path("images") / split / f"{i:06d}.png"
        save_png_uint(img_uint, out_dir / rel_img)

        label = {
            "split": split,
            "index": int(i),
            "seed": int(sample_seed),
            "image": str(rel_img).replace("\\", "/"),
            "layer": layer,
            "params_flat": flat_sample,
            "params": _unflatten(flat_sample),
            "sim_params": sim_params,
            "ring_radii_px": _compute_ring_radii_px(sim_params, pixel_size_m=image.pixel_size_m, m_max=30),
        }
        append_jsonl(labels_path, label)

        if save_maps:
            np.save(out_dir / maps_dir / f"{i:06d}_t.npy", maps["t_m"])
            np.save(out_dir / maps_dir / f"{i:06d}_phi.npy", maps["phi_rad"])
            np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal01"])


def generate_dataset_once_then_split(cfg: Dict[str, Any], out_dir: Path, workers: int = 1) -> None:
    """
    生成“样本池”后再划分，确保 train/val/test 无重复污染。
    对于 split_policy 不同的情况（如 train=iid, val/test=ood），会按 policy 分别生成各自样本池再划分。
    """
    img_cfg = cfg["image"]
    image_spec = {
        "height": int(img_cfg["height"]),
        "width": int(img_cfg["width"]),
        "pixel_size_m": float(img_cfg["pixel_size_m"]),
        "bit_depth": int(img_cfg.get("bit_depth", 8)),
        "gamma": float(img_cfg.get("gamma", 1.0)),
    }
    layer = str(cfg["dataset"].get("save_layer", "L2")).upper()
    save_maps = bool(cfg["dataset"].get("save_gt_maps", False))

    ds = cfg["dataset"]
    counts = {"train": int(ds["num_train"]), "val": int(ds["num_val"]), "test": int(ds["num_test"])}
    splits = ["train", "val", "test"]

    # 清理旧标签（避免重复 append）
    for sp in splits:
        p = out_dir / "labels" / f"{sp}.jsonl"
        if p.exists():
            p.unlink()
        ensure_dir(out_dir / "images" / sp)

    groups = _group_splits_by_policy(cfg, splits)
    sampling_method = str(cfg["sampling"].get("method", "sobol"))

    # policy 分组生成：每个 policy 一个“样本池”，再切给对应 splits
    for pol, pol_splits in groups.items():
        n_total = sum(counts[s] for s in pol_splits)
        if n_total <= 0:
            continue

        params_cfg = _effective_params_cfg(cfg, pol_splits[0])
        flat_params, meta = sample_params(
            n=n_total,
            method=sampling_method,
            seed=int(cfg["seed"]) + (0 if pol == "iid" else 1234567),
            param_cfg=params_cfg,
        )
        meta = dict(meta)
        meta["image"] = {"pixel_size_m": float(image_spec["pixel_size_m"])}
        meta["_cfg_camera"] = cfg.get("camera", {}) or {}
        meta["_cfg_light"] = cfg.get("light", {}) or {}

        # 每样本独立 seed：policy 之间错开
        base_rng = np.random.default_rng(int(cfg["seed"]) + (99991 if pol == "iid" else 199991))
        per_sample_seeds = base_rng.integers(0, 2**31 - 1, size=n_total, dtype=np.int64)

        # 分配到各 split：保持确定性（同配置同seed同划分）
        split_local_index = {s: 0 for s in pol_splits}

        # 任务列表按生成顺序排列，便于主进程顺序写 jsonl
        tasks: List[Dict[str, Any]] = []
        cursor = 0
        for s in pol_splits:
            for _ in range(counts[s]):
                i_local = split_local_index[s]
                split_local_index[s] += 1

                flat_sample = {k: float(v[cursor]) for k, v in flat_params.items()}
                task = {
                    "out_dir": str(out_dir),
                    "split": s,
                    "local_index": int(i_local),
                    "seed": int(per_sample_seeds[cursor]),
                    "image_spec": image_spec,
                    "cfg": cfg,
                    "params_cfg": params_cfg,
                    "flat_sample": flat_sample,
                    "meta": meta,
                    "layer": layer,
                    "save_maps": save_maps,
                }
                tasks.append(task)
                cursor += 1

        # 执行渲染
        if workers and int(workers) > 1:
            with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                it = ex.map(_render_one_sample, tasks, chunksize=32)
                for label in tqdm(it, total=len(tasks), desc=f"generate_pool:{pol}", ncols=100):
                    append_jsonl(out_dir / "labels" / f"{label['split']}.jsonl", label)
        else:
            for task in tqdm(tasks, desc=f"generate_pool:{pol}", ncols=100):
                label = _render_one_sample(task)
                append_jsonl(out_dir / "labels" / f"{label['split']}.jsonl", label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="YAML 配置路径")
    ap.add_argument("--output_dir", type=str, default=None, help="覆盖 YAML 的 output_dir")
    ap.add_argument("--num_train", type=int, default=None, help="覆盖 dataset.num_train（便于 smoke test）")
    ap.add_argument("--num_val", type=int, default=None, help="覆盖 dataset.num_val（便于 smoke test）")
    ap.add_argument("--num_test", type=int, default=None, help="覆盖 dataset.num_test（便于 smoke test）")
    ap.add_argument("--workers", type=int, default=1, help="并行进程数（Windows 建议 2~8；过大容易被磁盘IO限制）")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = _load_yaml(cfg_path)

    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg["output_dir"])
    ensure_dir(out_dir / "labels")

    # 保存最终配置（便于复现实验）
    cfg_resolved = copy.deepcopy(cfg)
    cfg_resolved["config_source"] = str(cfg_path).replace("\\", "/")
    dump_yaml(out_dir / "dataset_config_resolved.yaml", cfg_resolved)

    # 清理旧标签（避免重复 append）
    for sp in ("train", "val", "test"):
        p = out_dir / "labels" / f"{sp}.jsonl"
        if p.exists():
            p.unlink()

    ds = cfg["dataset"]
    if args.num_train is not None:
        ds["num_train"] = int(args.num_train)
    if args.num_val is not None:
        ds["num_val"] = int(args.num_val)
    if args.num_test is not None:
        ds["num_test"] = int(args.num_test)

    # 默认：先生成样本池再划分（按 policy 分组），避免 train/val/test 污染
    ensure_dir(out_dir / "labels")
    generate_dataset_once_then_split(cfg, out_dir, workers=int(args.workers))

    # 额外写一个轻量 manifest
    manifest = {
        "output_dir": str(out_dir).replace("\\", "/"),
        "splits": {
            "train": int(ds["num_train"]),
            "val": int(ds["num_val"]),
            "test": int(ds["num_test"]),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


