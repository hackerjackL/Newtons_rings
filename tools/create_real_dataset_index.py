
#!/usr/bin/env python3
"""
Tool to index a folder of real images into a JSONL dataset manifest.
"""
import argparse
import json
from pathlib import Path
from PIL import Image
import os

def main():
    parser = argparse.ArgumentParser(description="Create JSONL index for real images")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file path")
    parser.add_argument("--pixel_size_m", type=float, default=5.0e-6, help="Pixel size in meters")
    parser.add_argument("--start_index", type=int, default=0, help="Starting index")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    output_path = Path(args.output)
    
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    
    with output_path.open("w", encoding="utf-8") as f:
        idx = args.start_index
        for root, dirs, files in os.walk(image_dir):
            for file in sorted(files):
                if Path(file).suffix.lower() in valid_exts:
                    rel_path = os.path.relpath(os.path.join(root, file), output_path.parent.parent)
                    # Assuming output is in dataset_root/labels/test.jsonl
                    # And images are in dataset_root/images_real/
                    
                    # Or we just store relative path to dataset root
                    # Let's try to find relative path from where the script is run or dataset root
                    
                    # A robust way is to store relative path from dataset root.
                    # User should run this such that image_dir is inside dataset root?
                    # Or we store absolute path if dataset_utils handles it?
                    # dataset_utils joins root_dir + rel_path.
                    # So if image_dir is /data/dataset/real_images and root_dir is /data/dataset
                    # rel_path should be real_images/img.png
                    
                    # Let's assume user provides --dataset_root logic implicitly by where they put the file.
                    # We'll just write the filename or relative path from image_dir, prefixed?
                    
                    # Simple hack: just write the path relative to the --output file's parent directory (labels dir)
                    # dataset_utils joins (root_dir, rel_path). 
                    # If root_dir is passed to dataset_utils, it expects rel_path to be from there.
                    
                    # Let's just use the filename for now and assume user organizes folders.
                    # Or better: let user specify the relative prefix.
                    
                    # For now, just using the relative path from the provided image_dir
                    # plus the image_dir name itself if it's relative?
                    
                    # Let's make it simple: We store path relative to `image_dir`'s parent?
                    # Actually, let's just store the path provided by `image_dir` / filename
                    # relative to the current CWD?
                    
                    # Standard practice: images are in `images_real/` inside dataset root.
                    # We construct path "images_real/filename".
                    
                    p = Path(root) / file
                    # Try to make it relative to common base?
                    # Let's just use the path as is, assuming user puts it in right place.
                    
                    # Metadata
                    # Try to parse R from filename? e.g. "img_R0.5m.png"
                    # This is domain specific.
                    
                    obj = {
                        "index": idx,
                        "split": "test",
                        "image": str(p), # Absolute or relative path
                        "is_real": True,
                        "sim_params": {
                            # "curvature_radius_m": 0.5, # Optional: parse from filename if possible
                        },
                        "params_flat": {
                            "pixel_size_m": args.pixel_size_m
                        }
                    }
                    
                    f.write(json.dumps(obj) + "\n")
                    idx += 1
    
    print(f"Indexed {idx - args.start_index} images to {output_path}")

if __name__ == "__main__":
    main()
