from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Tuple
import time
import concurrent.futures

import numpy as np
import torch
from tqdm import tqdm

from newton_rings_torch.config_utils import dataset_tracks, effective_camera_cfg, effective_light_cfg, effective_optics_cfg, effective_params_cfg, merge_cfg
from newton_rings_torch.io_utils import append_jsonl, ensure_dir
from .rendering.single_sample_torch import save_results_torch, build_sample_params_torch, NewtonRingsSimulatorTorch, ImageSpec
from newton_rings_torch.sampling import sample_params


def generate_dataset_once_then_split_torch(cfg: Dict[str, Any], out_dir: Path, device: str = "cpu", dtype: str = "float32", micro_batch: int = 1, compile: bool = False) -> None:
    img_cfg = cfg["image"]
    image_spec = {
        "height": int(img_cfg["height"]), 
        "width": int(img_cfg["width"]), 
        "pixel_size_m": float(img_cfg["pixel_size_m"]), 
        "bit_depth": int(img_cfg.get("bit_depth", 8)), 
        "gamma": float(img_cfg.get("gamma", 1.0))
    }
    
    layer = str(cfg["dataset"].get("save_layer", "L2")).upper()
    save_maps = bool(cfg["dataset"].get("save_gt_maps", False))
    
    ds = cfg["dataset"]
    domains = ds.get("domains", None)
    
    # Construct Split Configs
    domain_configs = {}
    all_splits = []
    
    if isinstance(domains, dict) and domains:
        for domain_name, domain_cfg in domains.items():
            if not isinstance(domain_cfg, dict): continue
            domain_configs[domain_name] = {
                "train": int(domain_cfg.get("train", 0)), 
                "val": int(domain_cfg.get("val", 0)), 
                "test": int(domain_cfg.get("test", 0)), 
                "policy": str(domain_cfg.get("policy", "iid")).lower()
            }
            for split_type in ["train", "val", "test"]:
                if domain_configs[domain_name][split_type] > 0:
                    all_splits.append(f"{domain_name}/{split_type}")
    else:
        # Backward compatibility for named_splits or default
        named_splits = ds.get("named_splits", None)
        if isinstance(named_splits, dict) and named_splits:
            if "train" in named_splits or "val" in named_splits or "test_iid" in named_splits:
                domain_configs["iid"] = {"train": int(named_splits.get("train", 0)), "val": int(named_splits.get("val", 0)), "test": int(named_splits.get("test_iid", 0)), "policy": "iid"}
                for split_type in ["train", "val", "test"]:
                    if domain_configs["iid"][split_type] > 0:
                        all_splits.append(f"iid/{split_type}")
            for split_name, count in named_splits.items():
                if split_name.startswith("test_ood_"):
                    domain_name = split_name.replace("test_ood_", "")
                    domain_configs[domain_name] = {"train": 0, "val": 0, "test": int(count), "policy": "ood"}
                    if domain_configs[domain_name]["test"] > 0:
                        all_splits.append(f"{domain_name}/test")
        else:
            domain_configs = {"default": {"train": int(ds.get("num_train", 0)), "val": int(ds.get("num_val", 0)), "test": int(ds.get("num_test", 0)), "policy": "iid"}}
            for split_type in ["train", "val", "test"]:
                if domain_configs["default"][split_type] > 0:
                    all_splits.append(f"default/{split_type}")

    tracks = dataset_tracks(cfg)
    
    # Prepare directories
    for split_name in all_splits:
        label_file = split_name.replace("/", "_") + ".jsonl"
        p = out_dir / "labels" / label_file
        if p.exists(): p.unlink()
        domain_name, split_type = split_name.split("/", 1)
        if save_maps: ensure_dir(out_dir / "maps" / domain_name / split_type)

    sampling_method = str(cfg["sampling"].get("method", "sobol"))
    
    # Init Simulator (once per run)
    sim_dtype = getattr(torch, dtype)
    sim_spec = ImageSpec(**image_spec)
    simulator = NewtonRingsSimulatorTorch(image=sim_spec, device=device, dtype=sim_dtype, compile=compile)
    
    # IO Thread Pool
    # We limit max_workers to avoid too many open files/threads.
    # We will also implement backpressure in the loop.
    max_io_workers = 4
    io_executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_io_workers)

    # Config Validation (Strict Mode)
    _validate_config_keys(cfg)

    for domain_name, domain_cfg in domain_configs.items():
        domain_policy = domain_cfg["policy"]
        domain_overrides = ds.get("domain_overrides", {}).get(domain_name, {})
        
        for split_type in ["train", "val", "test"]:
            n_samples = domain_cfg[split_type]
            if n_samples <= 0: continue
            
            split_name = f"{domain_name}/{split_type}"
            domain_cfg_merged = merge_cfg_for_domain(cfg, domain_name, domain_overrides)
            
            generate_domain_split_torch_batched(
                cfg=domain_cfg_merged, 
                split_name=split_name, 
                n_samples=n_samples, 
                policy=domain_policy, 
                image_spec=image_spec, 
                layer=layer, 
                save_maps=save_maps, 
                tracks=tracks, 
                out_dir=out_dir, 
                sampling_method=sampling_method, 
                base_seed=int(cfg.get("seed", 42)), 
                simulator=simulator,
                micro_batch=int(micro_batch),
                io_executor=io_executor
            )
            
    io_executor.shutdown(wait=True)


def merge_cfg_for_domain(base_cfg: Dict[str, Any], domain_name: str, domain_overrides: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base_cfg)
    if domain_overrides:
        for k in ["light", "camera", "optics", "params", "constraints"]:
            if k in domain_overrides:
                merged[k] = merge_cfg(merged.get(k, {}), domain_overrides[k])
    return merged


def generate_domain_split_torch_batched(
    cfg: Dict[str, Any], 
    split_name: str, 
    n_samples: int, 
    policy: str, 
    image_spec: Dict[str, Any], 
    layer: str, 
    save_maps: bool, 
    tracks: tuple, 
    out_dir: Path, 
    sampling_method: str, 
    base_seed: int, 
    simulator: NewtonRingsSimulatorTorch,
    micro_batch: int,
    io_executor: concurrent.futures.ThreadPoolExecutor
) -> None:
    
    params_cfg = effective_params_cfg(cfg, split_name)
    
    import hashlib
    # Use stable hash for reproducibility
    split_hash = int(hashlib.md5(split_name.encode("utf-8")).hexdigest(), 16)
    
    # Sample ALL params on CPU first (Sobol/Random needs global view or sequential)
    # Using existing sampling infrastructure to guarantee match with original pipeline
    flat_params_all, meta_sample = sample_params(n=n_samples, method=sampling_method, seed=base_seed + split_hash % 1000000, param_cfg=params_cfg)
    
    # Prepare Meta
    meta = dict(meta_sample)
    meta["image"] = {"pixel_size_m": float(image_spec["pixel_size_m"])}
    meta["_cfg_camera"] = effective_camera_cfg(cfg, split_name)
    meta["_cfg_light"] = effective_light_cfg(cfg, split_name)
    meta["_cfg_optics"] = effective_optics_cfg(cfg, split_name)
    meta["_seed_base"] = base_seed
    
    # Per-sample seeds
    base_rng = np.random.default_rng(base_seed + split_hash % 1000000)
    per_sample_seeds = base_rng.integers(0, 2**31 - 1, size=n_samples, dtype=np.int64)
    
    label_file_path = out_dir / "labels" / (split_name.replace("/", "_") + ".jsonl")
    
    # Batch Processing
    # We iterate in chunks of micro_batch
    batch_size = max(1, micro_batch)
    
    # Max pending IO tasks for backpressure
    max_pending_tasks = max(16, 4 * 4) # Hardcoded 4 workers assumed if not passed
    # Actually we can get worker count from executor if accessible, or pass it in.
    # To keep signature clean, let's just use a reasonable default.
    
    futures = []
    
    for i0 in tqdm(range(0, n_samples, batch_size), desc=f"gen_torch:{split_name}", ncols=100):
        i1 = min(i0 + batch_size, n_samples)
        curr_batch_size = i1 - i0
        
        # 1. Prepare Batch Params (List of Dicts -> Dict of Lists/Tensors?)
        # Simulator needs Dict of Tensors for batching.
        
        batch_seeds = per_sample_seeds[i0:i1]
        
        # We need to run "build_sample_params" for each sample to apply constraints/noise logic on CPU
        # This part is sequential-ish unless we parallelize it. But it's fast.
        # However, simulator.render takes "params" which are physics parameters.
        # "flat_params_all" are the raw sampled values (0-1 or range).
        # We need to convert flat -> structured params for each sample.
        
        batch_params_list = []
        batch_flat_samples = []
        
        for idx in range(curr_batch_size):
            global_idx = i0 + idx
            flat_sample = {k: float(v[global_idx]) for k, v in flat_params_all.items()}
            batch_flat_samples.append(flat_sample)
            
            # This calls logic to derive dependent params (t, etc) and apply constraints
            # We use a temp numpy RNG for constraints to match original logic
            sample_rng = np.random.default_rng(batch_seeds[idx])
            
            p, f = build_sample_params_torch(flat_sample, meta, cfg, params_cfg, image_spec, policy, sample_rng, split_name)
            
            # Inject CCM and AE params from config if present
            # build_sample_params_torch only processes sampled params
            # We need to manually propagate the fixed list/bool params from cfg
            
            # Merge logic: cfg -> domain_cfg -> params -> p
            # domain_cfg is passed as 'cfg' to this function (it is domain_cfg_merged)
            
            # Check for isp_ccm in cfg['params'] or top level?
            # merge_cfg_for_domain merges into keys.
            # In yaml: params: isp_ccm: ...
            # So it should be in cfg['params']['isp_ccm']
            
            if "params" in cfg:
                for key in ["isp_ccm", "isp_auto_exposure", "camera_apply_ccm"]:
                    if key in cfg["params"]:
                        p[key] = cfg["params"][key]
            
            batch_params_list.append(p)
            
        # 2. Collate params into Batched Dict of Tensors
        # Keys in p are uniform across batch
        batched_params = {}
        keys = batch_params_list[0].keys()
        
        for k in keys:
            # Collect values. Values can be floats, ints, strings, arrays (CCM).
            # We only stack numericals. Strings/configs assumed constant or we check.
            vals = [p[k] for p in batch_params_list]
            v0 = vals[0]
            
            if isinstance(v0, (float, int, bool)):
                batched_params[k] = torch.tensor(vals, dtype=simulator.dtype if isinstance(v0, float) else None, device=simulator.device)
            elif isinstance(v0, (list, np.ndarray, torch.Tensor)):
                # e.g. CCM (3,3) -> stack to (B, 3, 3)
                # WB (3,) -> (B, 3)
                # If numpy/list, convert to tensor
                ts = [torch.as_tensor(v, device=simulator.device) for v in vals]
                batched_params[k] = torch.stack(ts, dim=0)
            else:
                # Strings or other objects. Assume constant for batch optimization.
                # If they vary, we might have issues if simulator expects scalar.
                # But simulator handles scalar fallback.
                batched_params[k] = v0 # Take first
                
        # 3. Render Batch on GPU
        # Generator for noise. We can't easily pass list of generators.
        # But we passed seeds. Simulator uses one generator for the batch?
        # Standard Torch approach: one generator, state advances.
        # To strictly match per-sample seed, we would need to re-seed per sample in a loop inside simulator.
        # But that breaks batching.
        # "Scientific Correctness": For noise (Poisson/Gauss), we want statistical correctness.
        # It's acceptable to use one generator seeded with a base seed for the batch, 
        # provided the sequence is deterministic.
        # Or, we can generate noise on CPU with per-sample RNG and pass it? Too slow.
        # Compromise: Seed generator with batch_seeds[0] (or hash of it). 
        # This makes the batch deterministic based on first seed.
        
        batch_rng = torch.Generator(device=simulator.device)
        batch_rng.manual_seed(int(batch_seeds[0]))
        
        # Render
        outs, maps = simulator.render_tracks(batched_params, batch_rng, tracks=tracks, layer=layer, return_maps=save_maps)
        
        # 4. Offload Saving (Async IO)
        # Move results to CPU first? Or let IO thread do it?
        # Moving to CPU is fast.
        
        outs_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in outs.items()}
        maps_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in maps.items()}
        
        # _meta is inside outs.
        
        # We need to unpack batch back to individual samples for saving
        # outs keys: 'raw', 'srgb', '_meta'
        # 'raw': (B, H, W)
        # 'srgb': (B, H, W, 3)
        # '_meta': dict of scalars (constant for batch)
        
        # Note: We need to reconstruct per-sample output dict
        
        for idx in range(curr_batch_size):
            global_idx = i0 + idx
            
            # Reconstruct single sample output dict
            sample_outs = {}
            for k, v in outs_cpu.items():
                if k == "_meta":
                    sample_outs["_meta"] = v # Shared meta
                    continue
                # Slice batch
                sample_outs[k] = v[idx]
                
            sample_maps = {}
            for k, v in maps_cpu.items():
                sample_maps[k] = v[idx]
                
            # Task dict for saving
            save_task = {
                "out_dir": str(out_dir),
                "split": split_name,
                "local_index": int(global_idx),
                "seed": int(batch_seeds[idx]),
                "flat_sample": batch_flat_samples[idx],
                "meta": meta,
                "outs": sample_outs,
                "maps": sample_maps,
                "save_maps": save_maps,
                "label_path": label_file_path,
                "policy": policy,
                "sim_params": batch_params_list[idx], # Save the specific params used
                "constraints": cfg.get("constraints", {})
            }
            
            # Backpressure: Check if too many IO tasks are pending
            # If so, wait for some to finish to prevent OOM.
            while len(futures) > max_pending_tasks:
                 # Wait for at least one
                 done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                 for f in done:
                     f.result() # Propagate exceptions
                     futures.remove(f)
            
            # Submit to thread pool
            def _save_safe(t):
                try:
                    save_results_torch(t)
                except Exception as e:
                    print(f"[Error] IO failed for sample {t['split']}/{t['local_index']} (seed={t['seed']}): {e}")
                    raise e
            futures.append(io_executor.submit(_save_safe, save_task))
            
            # Clean up finished futures to prevent memory buildup
            done_futures = [f for f in futures if f.done()]
            for f in done_futures:
                f.result() # Check for exceptions
                futures.remove(f)

    # Wait for remaining
    for f in concurrent.futures.as_completed(futures):
        f.result()


def _validate_config_keys(cfg: Dict[str, Any]) -> None:
    """
    Validate top-level and critical second-level keys in config to catch typos.
    """
    ALLOWED_TOP = {
        "version",
        "output_dir",
        "seed",
        "image",
        "dataset",
        "sampling",
        "params",
        "constraints",
        "light",
        "camera",
        "optics",
        "isp",
        "ood_overrides",
        "ood_camera_overrides",
        "ood_light_overrides",
        "ood_optics_overrides",
    }
    ALLOWED_IMAGE = {"width", "height", "pixel_size_m", "bit_depth", "gamma"}
    ALLOWED_DATASET = {
        "name",
        "description",
        "tracks",
        "domains",
        "domain_overrides",
        "num_train",
        "num_val",
        "num_test",
        "named_splits",
        "split_policy",
        "split_overrides",
        "sequence",
        "save_layer",
        "save_gt_maps",
    }
    
    # Check top level
    unknown_top = set(cfg.keys()) - ALLOWED_TOP
    if unknown_top:
        raise ValueError(f"Unknown top-level config keys: {unknown_top}. Allowed: {sorted(ALLOWED_TOP)}")
        
    # Check image section
    if "image" in cfg:
        unknown_img = set(cfg["image"].keys()) - ALLOWED_IMAGE
        if unknown_img:
            raise ValueError(f"Unknown keys in 'image' config: {unknown_img}. Allowed: {ALLOWED_IMAGE}")
            
    # Check dataset section
    if "dataset" in cfg:
        unknown_ds = set(cfg["dataset"].keys()) - ALLOWED_DATASET
        if unknown_ds:
             raise ValueError(f"Unknown keys in 'dataset' config: {unknown_ds}. Allowed: {sorted(ALLOWED_DATASET)}")
