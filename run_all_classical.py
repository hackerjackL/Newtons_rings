import subprocess
import os
from pathlib import Path
from tqdm import tqdm
import time
import shutil

import argparse

def run_classical_experiments(benchmark_level="easy"):
    dataset_root = f"out/benchmark_{benchmark_level}"
    base_save_root = f"runs/benchmark_{benchmark_level}/classical"
    conda_env = "luohaowen"
    
    if not os.path.exists(dataset_root):
        print(f"Error: Dataset root {dataset_root} does not exist.")
        return
    
    scripts = {
        "ftp": "baselines/methods/classical/fourier_transform.py",
        "hough": "baselines/methods/classical/hough_transform.py",
        "phase": "baselines/methods/classical/phase_unwrapping.py",
        "template": "baselines/methods/classical/template_matching.py",
        "wavelet": "baselines/methods/classical/wavelet_transform.py"
    }
    
    modes = ["raw", "rgb"]
    physics_options = [True, False] # 物理参数对比维度
    
    tasks = []
    for use_physics in physics_options:
        for mode in modes:
            for method, script_path in scripts.items():
                tasks.append({
                    "mode": mode,
                    "method": method,
                    "script": script_path,
                    "use_physics": use_physics
                })
    
    print(f"🚀 Starting {len(tasks)} Classical Baseline Experiments (Physics vs No-Physics)...")
    
    for task in tqdm(tasks, desc="Classical Progress"):
        mode = task['mode']
        method = task['method']
        script = task['script']
        use_physics = task['use_physics']
        
        physics_suffix = "physics" if use_physics else "nophysics"
        save_dir = os.path.join(base_save_root, f"{method}_{mode}_{physics_suffix}")
        
        # Check if done
        if os.path.exists(os.path.join(save_dir, f"metrics_{mode}.json")):
             continue
             
        cmd = [
            "conda", "run", "--no-capture-output", "-n", conda_env, "python", "-u", script,
            "--dataset_root", dataset_root,
            "--mode", mode,
            "--save_dir", save_dir
        ]
        
        if use_physics:
            cmd.append("--use_physics")
        
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
             print(f"\n[Error] Failed: {method}-{mode}-{physics_suffix}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all classical baseline experiments")
    parser.add_argument("--level", type=str, default="easy", choices=["easy", "medium", "hard"], help="Benchmark level")
    args = parser.parse_args()
    
    run_classical_experiments(benchmark_level=args.level)
