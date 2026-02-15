from pathlib import Path
from typing import Any, Dict, Tuple
import torch
import numpy as np

from newton_rings_torch.config_utils import unflatten
from ..core.simulator_torch import ImageSpec, NewtonRingsSimulatorTorch
from newton_rings_torch.io_utils import ensure_dir, save_png_uint, append_jsonl
from newton_rings_torch.label_builder import domains_from_sim_params, obs_meta_from_sim_params
from newton_rings_torch.rendering.params_builder import build_sample_params
from .sequence_torch import render_sequence_torch
from newton_rings_torch.ring_radii import coherence_magnitude_by_order, compute_ring_radii_px, compute_ring_radii_px_axes
from newton_rings_torch.measurability import summarize_fringe_measurability
from newton_rings_torch.rendering.constraints import enforce_constraints


def render_one_sample_torch(task: Dict[str, Any]) -> Dict[str, Any]:
    out_dir = Path(task["out_dir"])
    split = str(task["split"])
    i = int(task["local_index"])
    if "/" in split:
        domain_name, split_type = split.split("/", 1)
        save_split_path = f"{domain_name}/{split_type}"
    else:
        save_split_path = split
    sample_seed = int(task["seed"])
    layer = str(task["layer"]).upper()
    save_maps = bool(task["save_maps"])
    policy = str(task.get("policy", "unknown"))
    tracks = tuple(str(x).lower() for x in (task.get("tracks") or ("srgb",)))
    img_cfg = task["image_spec"]
    image = ImageSpec(height=int(img_cfg["height"]), width=int(img_cfg["width"]), pixel_size_m=float(img_cfg["pixel_size_m"]), bit_depth=int(img_cfg.get("bit_depth", 8)), gamma=float(img_cfg.get("gamma", 1.0)))
    device = str(task.get("device", "cpu"))
    sim = NewtonRingsSimulatorTorch(image=image, device=device)
    g = torch.Generator(device=device)
    g.manual_seed(sample_seed)
    import numpy as np
    rng_np = np.random.default_rng(sample_seed)
    flat_sample = dict(task["flat_sample"])
    meta = dict(task["meta"])
    sim_params = build_sample_params(flat_sample, meta, image.height, image.width, rng_np)
    cam_cfg = meta.get("_cfg_camera", {}) or {}
    inst_cfg = (cam_cfg.get("instances", {}) or {}) if isinstance(cam_cfg, dict) else {}
    if bool(inst_cfg.get("enable", False)):
        ids_map = inst_cfg.get("split_instance_ids", {}) or {}
        if "/" in split:
            domain_name = split.split("/", 1)[0]
            allowed = ids_map.get(domain_name, None)
        else:
            allowed = None
        if allowed is None:
            allowed = ids_map.get(split, ids_map.get("default", None))
        if allowed is None:
            num_inst = int(inst_cfg.get("num_instances", 1))
            allowed = list(range(max(1, num_inst)))
        sim_params["camera_instance_id"] = int(torch.as_tensor(allowed, dtype=torch.int64)[torch.randint(0, len(allowed), (1,), generator=g).item()].item())
    else:
        sim_params["camera_instance_id"] = int(inst_cfg.get("default_instance_id", 0))
    enforce_constraints(flat_sample=flat_sample, sim_params=sim_params, meta=meta, cfg=task["cfg"], params_cfg=task["params_cfg"], rng=rng_np, pixel_size_m=image.pixel_size_m)
    sim_meta_out: Dict[str, Any] = {}
    if tracks == ("srgb",) and str(sim_params.get("camera_mode", "gray")).lower() in ("gray", "grayscale"):
        img_uint, maps = sim.render(sim_params, rng=g, layer=layer, return_maps=save_maps)
        rel_img = Path("images_srgb") / save_split_path / f"{i:06d}.png"
        ensure_dir(out_dir / "images_srgb" / save_split_path)
        save_png_uint(img_uint.cpu().numpy(), out_dir / rel_img)
        images_out = {"srgb": str(rel_img).replace("\\", "/")}
    else:
        outs, maps = sim.render_tracks(sim_params, rng=g, tracks=tracks, layer=layer, return_maps=save_maps)
        images_out = {}
        if "raw" in tracks and "raw" in outs:
            rel_raw = Path("images_raw") / save_split_path / f"{i:06d}.png"
            raw_np = outs["raw"].cpu().numpy()
            if raw_np.ndim == 3 and raw_np.shape[0] == 1:
                raw_np = raw_np[0]
            elif raw_np.ndim == 4 and raw_np.shape[0] == 1:
                raw_np = raw_np[0]
            if raw_np.ndim == 3 and raw_np.shape[-1] == 3:
                print(f"[Error] Unexpected 3-channel RAW detected. Converting to grayscale. split={split} index={i} shape={raw_np.shape} dtype={raw_np.dtype}")
                raw_f = raw_np.astype(np.float64)
                raw_np = np.round(0.2126 * raw_f[..., 0] + 0.7152 * raw_f[..., 1] + 0.0722 * raw_f[..., 2])
                raw_np = np.clip(raw_np, 0, 65535).astype(np.uint16)
            save_png_uint(raw_np, out_dir / rel_raw)
            images_out["raw"] = str(rel_raw).replace("\\", "/")
        if "srgb" in tracks and "srgb" in outs:
            rel_srgb = Path("images_srgb") / save_split_path / f"{i:06d}.png"
            srgb_np = outs["srgb"].cpu().numpy()
            if srgb_np.ndim == 4 and srgb_np.shape[0] == 1:
                srgb_np = srgb_np[0]
            save_png_uint(srgb_np, out_dir / rel_srgb)
            images_out["srgb"] = str(rel_srgb).replace("\\", "/")
        rel_img = Path(images_out.get("srgb", next(iter(images_out.values()), "")))
        meta_out = outs.get("_meta", {}) if isinstance(outs, dict) else {}
        if isinstance(meta_out, dict) and meta_out:
            sim_meta_out = dict(meta_out)
            sim_params["light_spectrum_meta"] = meta_out.get("light_spectrum")
            sim_params["camera_response_id"] = meta_out.get("camera_response_id")
            sim_params["camera_response_source"] = meta_out.get("camera_response_source")
            sim_params["camera_response_sha256"] = meta_out.get("camera_response_sha256")
    label = {"split": split, "index": int(i), "seed": int(sample_seed), "image": str(rel_img).replace("\\", "/"), "images": images_out, "layer": layer, "policy": policy, "params_flat": flat_sample, "params": unflatten(flat_sample), "sim_params": sim_params, "ring_radii_px": compute_ring_radii_px(sim_params, pixel_size_m=image.pixel_size_m, m_max=30)}
    label["domains"] = domains_from_sim_params(sim_params, image_rel=label["image"])
    label["obs_meta"] = obs_meta_from_sim_params(sim_params, sim_meta_out=sim_meta_out)
    cons = (task.get("cfg", {}) or {}).get("constraints", {}) or {}
    r_px_min = float(cons.get("r_px_min", 0.0))
    r_px_max = float(cons.get("r_px_max", 0.48 * min(sim_params["image_height"], sim_params["image_width"])))
    m_max_t4 = int(cons.get("m_max", 40))
    ring_axes = compute_ring_radii_px_axes(sim_params, pixel_size_m=image.pixel_size_m, m_max=m_max_t4)
    rings_in_fov = []
    for rr in ring_axes["rings"]:
        r_eq = float(rr.get("r_eq_px", -1.0))
        if r_px_min <= r_eq <= r_px_max:
            rings_in_fov.append(rr)
    label["fringe_gt"] = {"r_px_min": float(r_px_min), "r_px_max": float(r_px_max), "m_max": int(m_max_t4), "rings_in_fov": rings_in_fov}
    try:
        label["fringe_gt"]["coherence"] = coherence_magnitude_by_order(sim_params, ring_axes=ring_axes)
    except Exception:
        label["fringe_gt"]["coherence"] = None
    try:
        label["fringe_gt"]["measurability"] = summarize_fringe_measurability(fringe_gt=label["fringe_gt"], coherence=label["fringe_gt"].get("coherence"))
    except Exception:
        label["fringe_gt"]["measurability"] = {"bin": "unknown"}
    ds_cfg = (task.get("cfg", {}) or {}).get("dataset", {}) or {}
    seq_cfg = ds_cfg.get("sequence", {}) or {}
    seq_enable = bool(seq_cfg.get("enable", False)) or (int(seq_cfg.get("length", 1)) > 1)
    if seq_enable:
        g_seq = torch.Generator(device=device)
        g_seq.manual_seed(sample_seed)
        label["sequences"] = render_sequence_torch(sim=sim, sim_params=sim_params, task=task, sample_seed=sample_seed, split=split, i=i, layer=layer, tracks=tracks, out_dir=out_dir, rng=g_seq)
    if save_maps:
        maps_dir = out_dir / "maps" / save_split_path
        ensure_dir(maps_dir)
        import numpy as np
        if "t_m" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_t.npy", maps["t_m"].cpu().numpy())
        if "phi_rad" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_phi.npy", maps["phi_rad"].cpu().numpy())
        if "ideal01" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal01"].cpu().numpy())
        elif "ideal_rgb01" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal_rgb01"].cpu().numpy())
    return label


def build_sample_params_torch(
    flat_sample: Dict[str, float],
    meta: Dict[str, Any],
    cfg: Dict[str, Any],
    params_cfg: Dict[str, Any],
    image_spec: Dict[str, Any],
    policy: str,
    rng: Any,
    split_name: str = "default"
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    
    sim_params = build_sample_params(flat_sample, meta, int(image_spec["height"]), int(image_spec["width"]), rng)
    
    # Camera Instance Logic
    cam_cfg = meta.get("_cfg_camera", {}) or {}
    inst_cfg = (cam_cfg.get("instances", {}) or {}) if isinstance(cam_cfg, dict) else {}
    
    if bool(inst_cfg.get("enable", False)):
        ids_map = inst_cfg.get("split_instance_ids", {}) or {}
        allowed = None
        if "/" in split_name:
            domain_name = split_name.split("/", 1)[0]
            allowed = ids_map.get(domain_name, None)
        
        if allowed is None:
            allowed = ids_map.get(split_name, ids_map.get("default", None))
            
        if allowed is None:
            num_inst = int(inst_cfg.get("num_instances", 1))
            allowed = list(range(max(1, num_inst)))
            
        # Select random instance from allowed
        idx = rng.integers(0, len(allowed))
        sim_params["camera_instance_id"] = int(allowed[idx])
    else:
        sim_params["camera_instance_id"] = int(inst_cfg.get("default_instance_id", 0))

    enforce_constraints(flat_sample=flat_sample, sim_params=sim_params, meta=meta, cfg=cfg, params_cfg=params_cfg, rng=rng, pixel_size_m=image_spec["pixel_size_m"])
    
    return sim_params, flat_sample


def save_results_torch(task: Dict[str, Any]) -> None:
    # Unpack task
    out_dir = Path(task["out_dir"])
    split = str(task["split"])
    i = int(task["local_index"])
    sample_seed = int(task["seed"])
    flat_sample = task["flat_sample"]
    meta = task["meta"]
    outs = task["outs"]
    maps = task["maps"]
    save_maps = bool(task["save_maps"])
    label_path = Path(task["label_path"])
    policy = task["policy"]
    sim_params = task["sim_params"]
    
    if "/" in split:
        domain_name, split_type = split.split("/", 1)
        save_split_path = f"{domain_name}/{split_type}"
    else:
        save_split_path = split
    
    # Process outputs
    images_out = {}
    
    if "raw" in outs:
        rel_raw = Path("images_raw") / save_split_path / f"{i:06d}.png"
        ensure_dir(out_dir / rel_raw.parent)
        raw_np = outs["raw"].numpy()
        if raw_np.ndim == 3 and raw_np.shape[0] == 1:
            raw_np = raw_np[0]
        elif raw_np.ndim == 4 and raw_np.shape[0] == 1:
            raw_np = raw_np[0]
        if raw_np.ndim == 3 and raw_np.shape[-1] == 3:
            print(f"[Error] Unexpected 3-channel RAW detected. Converting to grayscale. split={split} index={i} shape={raw_np.shape} dtype={raw_np.dtype}")
            import numpy as np
            raw_f = raw_np.astype(np.float64)
            raw_np = np.round(0.2126 * raw_f[..., 0] + 0.7152 * raw_f[..., 1] + 0.0722 * raw_f[..., 2])
            raw_np = np.clip(raw_np, 0, 65535).astype(np.uint16)
        save_png_uint(raw_np, out_dir / rel_raw)
        images_out["raw"] = str(rel_raw).replace("\\", "/")
        
    if "srgb" in outs:
        rel_srgb = Path("images_srgb") / save_split_path / f"{i:06d}.png"
        ensure_dir(out_dir / rel_srgb.parent)
        srgb_np = outs["srgb"].numpy()
        if srgb_np.ndim == 4 and srgb_np.shape[0] == 1:
            srgb_np = srgb_np[0]
        save_png_uint(srgb_np, out_dir / rel_srgb)
        images_out["srgb"] = str(rel_srgb).replace("\\", "/")
        
    rel_img = Path(images_out.get("srgb", next(iter(images_out.values()), "")))
    
    # Meta out
    sim_meta_out = {}
    if "_meta" in outs:
        meta_out = outs.get("_meta", {})
        if meta_out:
            sim_meta_out = dict(meta_out)
            sim_params["light_spectrum_meta"] = meta_out.get("light_spectrum")
            sim_params["camera_response_id"] = meta_out.get("camera_response_id")
            sim_params["camera_response_source"] = meta_out.get("camera_response_source")
            sim_params["camera_response_sha256"] = meta_out.get("camera_response_sha256")

    # Build Label
    label = {
        "split": split, 
        "index": int(i), 
        "seed": int(sample_seed), 
        "image": str(rel_img).replace("\\", "/"), 
        "images": images_out, 
        "layer": "L2",
        "policy": policy, 
        "params_flat": flat_sample, 
        "params": unflatten(flat_sample), 
        "sim_params": sim_params, 
        "ring_radii_px": compute_ring_radii_px(sim_params, pixel_size_m=float(sim_params.get("pixel_size_m", meta["image"]["pixel_size_m"])), m_max=30)
    }
    
    label["domains"] = domains_from_sim_params(sim_params, image_rel=label["image"])
    label["obs_meta"] = obs_meta_from_sim_params(sim_params, sim_meta_out=sim_meta_out)
    
    # Fringe GT
    cons = task.get("constraints", {}) or {}
    r_px_min = float(cons.get("r_px_min", 0.0))
    r_px_max = float(cons.get("r_px_max", 0.48 * min(sim_params["image_height"], sim_params["image_width"])))
    m_max_t4 = int(cons.get("m_max", 40))
    ring_axes = compute_ring_radii_px_axes(sim_params, pixel_size_m=float(sim_params.get("pixel_size_m", meta["image"]["pixel_size_m"])), m_max=m_max_t4)
    rings_in_fov = []
    for rr in ring_axes["rings"]:
        r_eq = float(rr.get("r_eq_px", -1.0))
        if r_px_min <= r_eq <= r_px_max:
            rings_in_fov.append(rr)
    label["fringe_gt"] = {"r_px_min": float(r_px_min), "r_px_max": float(r_px_max), "m_max": int(m_max_t4), "rings_in_fov": rings_in_fov}
    
    try:
        label["fringe_gt"]["coherence"] = coherence_magnitude_by_order(sim_params, ring_axes=ring_axes)
    except Exception:
        label["fringe_gt"]["coherence"] = None
        
    try:
        label["fringe_gt"]["measurability"] = summarize_fringe_measurability(fringe_gt=label["fringe_gt"], coherence=label["fringe_gt"].get("coherence"))
    except Exception:
        label["fringe_gt"]["measurability"] = {"bin": "unknown"}
        
    # Append to jsonl
    append_jsonl(label_path, label)
    
    # Save maps
    if save_maps:
        maps_dir = out_dir / "maps" / save_split_path
        ensure_dir(maps_dir)
        import numpy as np
        if "t_m" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_t.npy", maps["t_m"].numpy())
        if "phi_rad" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_phi.npy", maps["phi_rad"].numpy())
        if "ideal01" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal01"].numpy())
        elif "ideal_rgb01" in maps:
            np.save(out_dir / maps_dir / f"{i:06d}_ideal.npy", maps["ideal_rgb01"].numpy())
