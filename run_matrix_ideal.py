import subprocess
import os
from pathlib import Path
from tqdm import tqdm

def run_dl(model, dataset_root, save_root):
    exp_name = f"{model}_ideal"
    save_dir = Path(save_root) / exp_name
    if (save_dir / "test_results.json").exists():
        return f"DL Skipped: {model}"
    
    cmd = [
        "conda", "run", "--no-capture-output", "-n", "luohaowen", "python", "baselines/methods/dl/run_dl.py",
        "--root", dataset_root,
        "--model", model,
        "--mode", "rgb",
        "--epochs", "50",
        "--batch_size", "16",
        "--save_dir", str(save_dir)
    ]
    
    try:
        subprocess.run(cmd, check=True)
        return f"DL Finished: {model}"
    except subprocess.CalledProcessError:
        return f"DL Failed: {model}"

def run_ml(model, dataset_root, save_root):
    save_dir = Path(save_root) / f"{model}_ideal"
    if (save_dir / f"results_combo_{model}_rgb.json").exists():
        return f"ML Skipped: {model}"
    
    cmd = [
        "conda", "run", "--no-capture-output", "-n", "luohaowen", "python", "baselines/methods/ml/run_ml.py",
        "--dataset_root", dataset_root,
        "--feature", "combo",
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
    save_dir = Path(save_root) / f"{method}_ideal"
    if (save_dir / "metrics_rgb.json").exists():
        return f"Classical Skipped: {method}"
    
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
    dataset_root = "out/benchmark_ideal"
    base_save_root = "runs/final_matrix_ideal"
    
    if not os.path.exists(dataset_root):
        print(f"Error: {dataset_root} not found.")
        return

    # All 9 Models
    dl_models = ["vit_b_16", "swin_t", "resnet18", "fno"]
    ml_models = ["svr", "ridge"]
    classical_methods = ["ftp", "hough", "phase"]
    
    print(f"🚀 Starting IDEAL Matrix Experiments (9 models total)...")
    results = []
    
    print("\n--- Running DL Group ---")
    for m in dl_models:
        results.append(run_dl(m, dataset_root, f"{base_save_root}/dl"))
        print(results[-1])
        
    print("\n--- Running ML Group ---")
    for m in ml_models:
        results.append(run_ml(m, dataset_root, f"{base_save_root}/ml"))
        print(results[-1])
        
    print("\n--- Running Classical Group ---")
    for m in classical_methods:
        results.append(run_classical(m, dataset_root, f"{base_save_root}/classical"))
        print(results[-1])
        
    print("\n--- Final Results Summary ---")
    for r in results:
        print(r)

if __name__ == "__main__":
    main()
