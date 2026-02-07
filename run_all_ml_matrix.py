import subprocess
import os
import time
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

def run_single_experiment(mode, feature, model, use_physics, dataset_root, save_root, conda_env):
    # 根据是否使用物理参数区分文件夹
    physics_suffix = "physics" if use_physics else "nophysics"
    save_dir = Path(save_root) / mode / f"{feature}_{model}_{physics_suffix}"
    result_file = save_dir / f"results_{feature}_{model}_{mode}.json"
    
    if result_file.exists():
        return f"Skipped: {mode}-{feature}-{model}-{physics_suffix}"
        
    cmd = [
        "conda", "run", "--no-capture-output", "-n", conda_env, "python", "-u", "baselines/methods/ml/run_ml.py",
        "--dataset_root", dataset_root,
        "--feature", feature,
        "--model", model,
        "--mode", mode,
        "--save_dir", str(save_dir)
    ]
    
    if not use_physics:
        cmd.append("--no_physics")
    
    # Set CPU affinity to prevent thread contention in high-core count systems
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "5"
    env["MKL_NUM_THREADS"] = "5"
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        return f"Finished: {mode}-{feature}-{model}-{physics_suffix}"
    except subprocess.CalledProcessError:
        return f"Failed: {mode}-{feature}-{model}-{physics_suffix}"

import argparse

def run_experiments(benchmark_level="easy"):
    dataset_root = f"out/benchmark_{benchmark_level}"
    save_root = f"runs/benchmark_{benchmark_level}/ml"
    conda_env = "luohaowen"
    
    if not os.path.exists(dataset_root):
        print(f"Error: Dataset root {dataset_root} does not exist.")
        return
    
    Path(save_root).mkdir(parents=True, exist_ok=True)
    
    features = ["hog", "lbp", "glcm", "gabor", "sobel", "fft", "polar", "combo"]
    models = ["rf", "svr", "xgb", "ridge", "knn"]
    modes = ["raw", "rgb"]
    physics_options = [True, False] # 物理参数对比维度
    
    tasks = []
    for use_physics in physics_options:
        for mode in modes:
            for feature in features:
                for model in models:
                    tasks.append((mode, feature, model, use_physics))
    
    # Conservative optimization: 4 parallel experiments, each using 5 cores.
    # Total CPU: 4 * 5 = 20 cores (Safe for SSH/OS stability)
    max_workers = 4 
    
    print(f"🚀 ML Matrix Mode: Starting {len(tasks)} experiments (Physics vs No-Physics) with {max_workers} parallel workers...")
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_single_experiment, m, f, mod, p, dataset_root, save_root, conda_env) for m, f, mod, p in tasks]
        
        for future in tqdm(as_completed(futures), total=len(tasks), desc="ML Matrix Progress"):
            result = future.result()
            if "Failed" in result:
                print(f"\n{result}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all ML matrix experiments")
    parser.add_argument("--level", type=str, default="easy", choices=["easy", "medium", "hard"], help="Benchmark level")
    args = parser.parse_args()
    
    run_experiments(benchmark_level=args.level)
