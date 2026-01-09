import sys
from pathlib import Path
import json
import numpy as np
from PIL import Image
import shutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from newton_rings_torch.config_utils import load_yaml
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

def compare_dirs(dir_seq: Path, dir_batch: Path):
    seq_images = sorted((dir_seq / "images_srgb").rglob("*.png"))
    bat_images = sorted((dir_batch / "images_srgb").rglob("*.png"))
    
    if len(seq_images) != len(bat_images):
        return {"error": "Count mismatch", "seq": len(seq_images), "batch": len(bat_images)}
        
    maes = []
    psnrs = []
    
    # Check consistency between sequential and batched execution
    # Note: Due to RNG seeding differences (per-sample vs per-batch),
    # pixel-exact matching is NOT expected for noisy images.
    # We check for statistical consistency.
    
    diff_means = []
    diff_stds = []
    
    for p_s, p_b in zip(seq_images, bat_images):
        img_s = np.array(Image.open(p_s).convert("RGB"), dtype=np.float32)
        img_b = np.array(Image.open(p_b).convert("RGB"), dtype=np.float32)
        
        m = _mae(img_s, img_b)
        p = _psnr(img_s, img_b)
        maes.append(m)
        psnrs.append(p)
        
        # Statistical checks
        diff_means.append(np.abs(np.mean(img_s) - np.mean(img_b)))
        diff_stds.append(np.abs(np.std(img_s) - np.std(img_b)))
        
    return {
        "count": len(seq_images), 
        "mae_mean": float(np.mean(maes)), 
        "mae_max": float(np.max(maes)),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_min": float(np.min(psnrs)),
        "diff_mean_avg": float(np.mean(diff_means)),
        "diff_std_avg": float(np.mean(diff_stds))
    }


def main():
    cfg = load_yaml(ROOT / "configs" / "vis512_publication_grade_mini.yaml")
    
    # Force minimal set for speed
    cfg["dataset"]["named_splits"] = {"test_iid": 4} # 4 samples
    cfg["image"]["width"] = 256
    cfg["image"]["height"] = 256
    
    out_seq = ROOT / "runs" / "test_batch_seq"
    out_batch = ROOT / "runs" / "test_batch_batched"
    
    if out_seq.exists(): shutil.rmtree(out_seq)
    if out_batch.exists(): shutil.rmtree(out_batch)
    
    # Run Sequential (micro_batch=1)
    print("Running Sequential (micro_batch=1)...")
    generate_dataset_once_then_split_torch(cfg, out_seq, device="cpu", dtype="float32", micro_batch=1)
    
    # Run Batched (micro_batch=4)
    print("Running Batched (micro_batch=4)...")
    generate_dataset_once_then_split_torch(cfg, out_batch, device="cpu", dtype="float32", micro_batch=4)
    
    res = compare_dirs(out_seq, out_batch)
    print("Batch Consistency Result:", json.dumps(res, indent=2))
    
    # Thresholds
    # MAE < 3.0 allows for random noise differences while ensuring signal is identical.
    # Diff Mean < 1.0 ensures global brightness is preserved.
    if res["mae_mean"] > 3.0:
        print(f"FAIL: Batching introduced significant deviation (MAE={res['mae_mean']:.4f}).")
        sys.exit(1)
    elif res["diff_mean_avg"] > 1.0:
        print(f"FAIL: Mean intensity deviation too high (Diff={res['diff_mean_avg']:.4f}).")
        sys.exit(1)
    else:
        print(f"PASS: Batching is statistically consistent (MAE={res['mae_mean']:.4f}).")


if __name__ == "__main__":
    main()
