import os
import json
import shutil
import random
from pathlib import Path

def create_demo_dataset(src_root, target_root, sample_count=10):
    datasets = ["vis512_raw", "vis512_relaxed", "vis512_hard", "vis512_limit_test"]
    src_root = Path(src_root)
    target_root = Path(target_root)
    
    os.makedirs(target_root, exist_ok=True)
    
    for ds_name in datasets:
        print(f"Processing {ds_name}...")
        ds_src = src_root / ds_name
        ds_target = target_root / ds_name
        
        if not ds_src.exists():
            print(f"Warning: {ds_src} not found, skipping.")
            continue
            
        os.makedirs(ds_target, exist_ok=True)
        
        # 1. Find all images
        all_images = []
        for root, _, files in os.walk(ds_src):
            for f in files:
                if f.endswith(".png"):
                    all_images.append(Path(root) / f)
        
        if not all_images:
            print(f"No images found in {ds_src}")
            continue
            
        # 2. Randomly sample 10 images
        sampled_images = random.sample(all_images, min(len(all_images), sample_count))
        sampled_rel_paths = [img.relative_to(ds_src) for img in sampled_images]
        
        # 3. Copy sampled images
        for rel_path in sampled_rel_paths:
            target_file = ds_target / rel_path
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ds_src / rel_path, target_file)
            
        # 4. Filter labels
        labels_src = ds_src / "labels"
        labels_target = ds_target / "labels"
        if labels_src.exists():
            labels_target.mkdir(parents=True, exist_ok=True)
            sampled_set = {str(p) for p in sampled_rel_paths}
            
            for label_file in labels_src.glob("*.jsonl"):
                filtered_lines = []
                with open(label_file, "r") as f:
                    for line in f:
                        data = json.loads(line)
                        # The 'image' field in jsonl is usually relative to the dataset root
                        if data.get("image") in sampled_set:
                            filtered_lines.append(line)
                
                if filtered_lines:
                    with open(labels_target / label_file.name, "w") as f:
                        f.writelines(filtered_lines)
        
        # 5. Copy manifest and config if they exist
        for meta_file in ["manifest.json", "dataset_config_resolved.yaml"]:
            if (ds_src / meta_file).exists():
                shutil.copy2(ds_src / meta_file, ds_target / meta_file)

    print(f"\nDemo dataset created at {target_root}")

if __name__ == "__main__":
    SRC = "/root/autodl-tmp/Newtons_rings/out"
    TARGET = "/root/autodl-tmp/data-paper/dataset_show"
    create_demo_dataset(SRC, TARGET)
