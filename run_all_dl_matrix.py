import subprocess
import os
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

def run_single_dl_experiment(model, mode, use_physics, dataset_root, save_root, conda_env):
    # 与 run_dl.py 中的 exp_name 命名规则保持一致
    # run_dl.py: exp_name = f"{model_name}_{mode}_pt{int(pretrained)}_phy{int(use_physics)}"
    # 这里我们强制 no_pretrained (pt0)
    exp_name = f"{model}_{mode}_pt0_phy{int(use_physics)}"
    save_dir = Path(save_root) / mode / exp_name
    
    # Check if already done (look for test_results.json)
    if (save_dir / "test_results.json").exists():
        return f"Skipped: {exp_name}"
        
    cmd = [
        "conda", "run", "--no-capture-output", "-n", conda_env, "python", "-u", "baselines/methods/dl/run_dl.py",
        "--root", dataset_root,
        "--model", model,
        "--mode", mode,
        "--epochs", "50", # Increased for training from scratch
        "--batch_size", "32",
        "--save_dir", str(save_dir),
        "--no_pretrained" # Prohibit downloading and use random initialization
    ]
    
    if use_physics:
        cmd.append("--use_physics")
    
    try:
        # DL 实验建议顺序跑，或者极低并发，因为显存有限
        subprocess.run(cmd, check=True)
        return f"Finished: {exp_name}"
    except subprocess.CalledProcessError:
        return f"Failed: {exp_name}"

import argparse

def run_dl_matrix(benchmark_level="easy"):
    if benchmark_level == "mixed":
        dataset_root = "out/benchmark_easy,out/benchmark_medium,out/benchmark_hard"
        save_root = "runs/benchmark_mixed/dl"
    else:
        dataset_root = f"out/benchmark_{benchmark_level}"
        save_root = f"runs/benchmark_{benchmark_level}/dl"
    
    conda_env = "luohaowen"
    
    # In mixed mode, we just check if the first one exists to be simple
    check_path = dataset_root.split(",")[0]
    if not os.path.exists(check_path):
        print(f"Error: Dataset root {check_path} does not exist.")
        return
    
    Path(save_root).mkdir(parents=True, exist_ok=True)
    
    models = [
        "resnet18", "resnet34", "efficientnet_b0", "mobilenet_v3", 
        "shufflenet_v2", "mnasnet", "squeezenet", "densenet121", 
        "convnext_tiny", "regnet_y_400mf", "vit_b_16", "swin_t"
    ]
    modes = ["raw", "rgb"]
    physics_options = [True, False]
    
    tasks = []
    for p in physics_options:
        for m in modes:
            for mod in models:
                tasks.append((mod, m, p))
    
    # Conservative VRAM optimization: Run 2 experiments in parallel.
    # Total VRAM: 2 * (4-9GB) = 8-18GB (Safe under 20GB limit)
    max_workers = 2
    
    print(f"🚀 DL Matrix Mode: Starting {len(tasks)} experiments with {max_workers} parallel workers...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_single_dl_experiment, mod, m, p, dataset_root, save_root, conda_env) for mod, m, p in tasks]
        
        for future in tqdm(as_completed(futures), total=len(tasks), desc="DL Matrix Progress"):
            result = future.result()
            if "Failed" in result:
                print(f"\n{result}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all DL matrix experiments")
    parser.add_argument("--level", type=str, default="easy", choices=["easy", "medium", "hard", "mixed"], help="Benchmark level")
    args = parser.parse_args()
    
    run_dl_matrix(benchmark_level=args.level)
