import sys
from pathlib import Path
import json
import numpy as np
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from newton_rings.config_utils import load_yaml
from newton_rings.dataset_generator import generate_dataset_once_then_split
from newton_rings_torch.dataset_generator_torch import generate_dataset_once_then_split_torch


def _mae(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.mean(np.abs(a - b)))

def _psnr(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return 20.0 * np.log10(255.0 / np.sqrt(mse))

def compare_dirs(dir_np: Path, dir_torch: Path):
    np_images = sorted((dir_np / "images_srgb").rglob("*.png"))
    th_images = sorted((dir_torch / "images_srgb").rglob("*.png"))
    assert len(np_images) == len(th_images)
    maes = []
    psnrs = []
    for p_np, p_th in zip(np_images, th_images):
        img_np = np.array(Image.open(p_np).convert("RGB"), dtype=np.uint8)
        img_th = np.array(Image.open(p_th).convert("RGB"), dtype=np.uint8)
        maes.append(_mae(img_np, img_th))
        psnrs.append(_psnr(img_np, img_th))
    return {"count": len(np_images), "mae_mean": float(np.mean(maes)), "psnr_mean": float(np.mean(psnrs))}


def main():
    cfg = load_yaml(ROOT / "configs" / "vis512_publication_grade_mini.yaml")
    out_np = ROOT / "runs" / "torch_equiv_np"
    out_th = ROOT / "runs" / "torch_equiv_torch"
    generate_dataset_once_then_split(cfg, out_np, workers=1)
    generate_dataset_once_then_split_torch(cfg, out_th, device="cpu", dtype="float32", micro_batch=1)
    res = compare_dirs(out_np, out_th)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
