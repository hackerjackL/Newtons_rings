import subprocess
import os
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def run_dl(model, dataset_root, save_root):
    exp_name = f"{model}_decoupled"
    save_dir = Path(save_root) / exp_name
    
    if (save_dir / "test_results.json").exists():
        return f"DL Skipped: {model}"
        
    cmd = [
        "conda", "run", "--no-capture-output", "-n", "luohaowen", "python", "baselines/methods/dl/run_dl.py",
        "--root", dataset_root,
        "--model", model,
        "--mode", "rgb",
        "--epochs", "20",
        "--batch_size", "16", # Reduced to 16 to avoid OOM on FNO
        "--save_dir", str(save_dir)
    ]
    
    try:
        subprocess.run(cmd, check=True)
        return f"DL Finished: {model}"
    except subprocess.CalledProcessError:
        return f"DL Failed: {model}"

def run_ml(model, dataset_root, save_root):
    save_dir = Path(save_root) / model
    # No skip, force rerun for new features
        
    cmd = [
        "conda", "run", "--no-capture-output", "-n", "luohaowen", "python", "baselines/methods/ml/run_ml.py",
        "--dataset_root", dataset_root,
        "--feature", "combo", # Using combo as a strong representative
        "--model", model,
        "--mode", "rgb",
        "--save_dir", str(save_dir)
    ]
    
    try:
        subprocess.run(cmd, check=True)
        return f"ML Finished: {model}"
    except subprocess.CalledProcessError:
        return f"ML Failed: {model}"

def run_classical(method, dataset_root, save_root):
    scripts = {
        "ftp": "baselines/methods/classical/fourier_transform.py",
        "hough": "baselines/methods/classical/hough_transform.py",
        "phase": "baselines/methods/classical/phase_unwrapping.py"
    }
    save_dir = Path(save_root) / method
    # No skip, force rerun for consistency
        
    cmd = [
        "conda", "run", "--no-capture-output", "-n", "luohaowen", "python", scripts[method],
        "--dataset_root", dataset_root,
        "--mode", "rgb",
        "--save_dir", str(save_dir)
    ]
    
    try:
        subprocess.run(cmd, check=True)
        return f"Classical Finished: {method}"
    except subprocess.CalledProcessError:
        return f"Classical Failed: {method}"

def main():
    # --- Configuration ---
    dataset_root = "out/benchmark_20k"
    base_save_root = "runs/final_matrix_20k"
    
    if not os.path.exists(dataset_root):
        print(f"Error: {dataset_root} not found. Please generate it first.")
        return

    # 4 DL Models
    dl_models = ["vit_b_16", "swin_t", "resnet18", "fno"]
    # 2 ML Models
    ml_models = ["svr", "ridge"]
    # 3 Classical Models
    classical_methods = ["ftp", "hough", "phase"]
    
    print(f"🚀 Starting Final Matrix Experiments (9 models total)...")
    
    # Run groups with parallelism where safe
    results = []
    
    print("\n--- Running DL Group (Sequential for VRAM safety) ---")
    # Run DL models one by one to avoid OOM
    for m in dl_models:
        results.append(run_dl(m, dataset_root, f"{base_save_root}/dl"))
        print(results[-1])
        
    print("\n--- Running ML Group (Sequential) ---")
    for m in ml_models:
        results.append(run_ml(m, dataset_root, f"{base_save_root}/ml"))
        print(results[-1])
        
    print("\n--- Running Classical Group (Sequential for Stability) ---")
    for m in classical_methods:
        results.append(run_classical(m, dataset_root, f"{base_save_root}/classical"))
        print(results[-1])
        
    print("\n--- Final Results Summary ---")
    for r in results:
        print(r)

if __name__ == "__main__":
    main()
