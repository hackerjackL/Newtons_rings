from pathlib import Path
from typing import Any, Dict, List, Tuple
import torch

from ..core.simulator_torch import NewtonRingsSimulatorTorch
from newton_rings_torch.io_utils import save_png_uint


def render_sequence_torch(sim: NewtonRingsSimulatorTorch, sim_params: Dict[str, Any], task: Dict[str, Any], sample_seed: int, split: str, i: int, layer: str, tracks: Tuple[str, ...], out_dir: Path, rng: torch.Generator) -> Dict[str, Any]:
    ds_cfg = (task.get("cfg", {}) or {}).get("dataset", {}) or {}
    seq_cfg = ds_cfg.get("sequence", {}) or {}
    length = int(seq_cfg.get("length", 1))
    length = int(max(1, min(length, int(seq_cfg.get("max_length", length)))))
    dt = float(seq_cfg.get("dt", 1.0))
    drift = seq_cfg.get("drift", {}) or {}
    device = str(task.get("device", "cpu"))
    def _random_walk(sigma: float) -> torch.Tensor:
        s = float(max(0.0, sigma))
        if length <= 1 or s <= 0:
            return torch.zeros((length,), dtype=torch.float64)
        steps = torch.normal(mean=0.0, std=s, size=(length - 1,))
        return torch.cat([torch.zeros((1,), dtype=torch.float64), torch.cumsum(steps, dim=0)], dim=0)
    dx_rw = _random_walk(float(drift.get("center_dx_px_sigma", 0.15)))
    dy_rw = _random_walk(float(drift.get("center_dy_px_sigma", 0.15)))
    t0_rw = _random_walk(float(drift.get("t0_m_sigma", 2.0e-8)))
    phi_rw = _random_walk(float(drift.get("phase_offset_rad_sigma", 0.05)))
    seq_tracks = []
    if "raw" in tracks:
        seq_tracks.append("raw")
    if "srgb" in tracks:
        seq_tracks.append("srgb")
    if not seq_tracks:
        seq_tracks = ["srgb"]
    seq_paths: Dict[str, List[str]] = {k: [] for k in seq_tracks}
    seq_frame_params: List[Dict[str, Any]] = []
    base_dx = float(sim_params.get("center_dx_px", 0.0))
    base_dy = float(sim_params.get("center_dy_px", 0.0))
    base_t0 = float(sim_params.get("t0_m", 0.0))
    base_phi = float(sim_params.get("phase_offset_rad", 0.0))
    for t_idx in range(length):
        sp_f = dict(sim_params)
        sp_f["center_dx_px"] = float(base_dx + float(dx_rw[t_idx].item()))
        sp_f["center_dy_px"] = float(base_dy + float(dy_rw[t_idx].item()))
        sp_f["t0_m"] = float(base_t0 + float(t0_rw[t_idx].item()))
        sp_f["phase_offset_rad"] = float((base_phi + float(phi_rw[t_idx].item())) % (2.0 * 3.141592653589793))
        g = torch.Generator(device=device)
        g.manual_seed(int(sample_seed) + 10007 * int(t_idx) + 17)
        outs_f, _maps_f = sim.render_tracks(sp_f, rng=g, tracks=tuple(seq_tracks), layer=layer, return_maps=False)
        for trk in seq_tracks:
            if trk not in outs_f:
                continue
            rel = Path(f"sequences_{trk}") / split / f"{i:06d}" / f"{t_idx:04d}.png"
            save_png_uint(outs_f[trk].cpu().numpy(), out_dir / rel)
            seq_paths[trk].append(str(rel).replace("\\", "/"))
        seq_frame_params.append({"t": int(t_idx), "time": float(t_idx) * float(dt), "center_dx_px": float(sp_f["center_dx_px"]), "center_dy_px": float(sp_f["center_dy_px"]), "t0_m": float(sp_f["t0_m"]), "phase_offset_rad": float(sp_f["phase_offset_rad"])})
    return {"length": int(length), "dt": float(dt), "tracks": seq_paths, "frame_params": seq_frame_params}
