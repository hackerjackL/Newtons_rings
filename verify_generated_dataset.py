
import json
import os
from pathlib import Path
import yaml

def verify_dataset(root_dir):
    print(f"Starting verification for: {root_dir}")
    root = Path(root_dir)
    
    # 1. Check manifest.json
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        print("[Error] manifest.json not found!")
        return
    
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    
    print(f"Manifest Version: {manifest.get('version')}")
    print(f"Tracks: {manifest.get('tracks')}")
    
    splits = manifest.get('splits', {})
    total_samples_expected = sum(splits.values())
    print(f"Total expected samples: {total_samples_expected}")

    # 2. Check labels and images
    label_dir = root / "labels"
    total_found_samples = 0
    missing_images = []
    offset_samples = []
    
    for label_file in label_dir.glob("*.jsonl"):
        print(f"Checking label file: {label_file.name}")
        count = 0
        with open(label_file, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                count += 1
                total_found_samples += 1
                
                # Check image existence
                img_rel = item.get('image')
                if img_rel:
                    img_path = root / img_rel
                    if not img_path.exists():
                        missing_images.append(str(img_rel))
                
                # Check center offset params
                sim_params = item.get('sim_params', {})
                dx = sim_params.get('center_dx_px')
                dy = sim_params.get('center_dy_px')
                
                if dx is not None and dy is not None:
                    offset_samples.append((dx, dy))
        
        expected_split_name = label_file.stem.replace('_', '/', 1) # industrial_sodium_train -> industrial_sodium/train
        # Handle cases where underscore might be in domain name
        # The manifest keys are like "industrial_sodium/train"
        if expected_split_name not in splits:
            # try finding the split name in manifest keys
            for k in splits.keys():
                if k.replace('/', '_') == label_file.stem:
                    expected_split_name = k
                    break

        expected_count = splits.get(expected_split_name, 0)
        if count != expected_count:
            print(f"[Warning] Count mismatch in {label_file.name}: found {count}, expected {expected_count}")
        else:
            print(f"  - {label_file.name}: {count} samples (OK)")

    # 3. Final Summary
    print("\n--- Summary ---")
    print(f"Total samples found in JSONL: {total_found_samples}")
    if total_found_samples == total_samples_expected:
        print("[Success] Total sample count matches manifest.")
    else:
        print(f"[Error] Total sample count mismatch! Found {total_found_samples}, expected {total_samples_expected}")

    if missing_images:
        print(f"[Error] Missing images: {len(missing_images)}")
        for m in missing_images[:5]:
            print(f"  - {m}")
    else:
        print("[Success] All images referenced in JSONL exist on disk.")

    if offset_samples:
        dxs = [s[0] for s in offset_samples]
        dys = [s[1] for s in offset_samples]
        print(f"Center offset range: dx:[{min(dxs):.2f}, {max(dxs):.2f}], dy:[{min(dys):.2f}, {max(dys):.2f}]")
        if abs(min(dxs)) <= 81 and max(dxs) <= 81:
            print("[Success] Center offset is within the reasonable range (±80).")
        else:
            print("[Warning] Center offset exceeds ±80 range!")
    else:
        print("[Warning] No center offset parameters found in sim_params.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Verify dataset integrity")
    parser.add_argument("--dataset_dir", default="out/vis512_final_benchmark", help="Path to the dataset directory")
    args = parser.parse_args()
    verify_dataset(args.dataset_dir)
