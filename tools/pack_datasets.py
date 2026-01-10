import os
import tarfile
import argparse
from pathlib import Path

def pack_dataset(dataset_name, out_dir="out", target_dir="datasets", max_size_mb=600):
    """
    Pack a dataset into multiple tar.gz volumes.
    """
    source_path = Path(out_dir) / dataset_name
    if not source_path.exists():
        print(f"Error: Source path {source_path} does not exist.")
        return

    os.makedirs(target_dir, exist_ok=True)
    
    max_size_bytes = max_size_mb * 1024 * 1024
    
    current_volume = 1
    current_volume_size = 0
    current_files = []
    
    # Collect all files
    all_files = []
    for root, _, files in os.walk(source_path):
        for f in files:
            file_path = Path(root) / f
            all_files.append(file_path)
    
    all_files.sort() # Ensure deterministic order
    
    def create_tar(volume_num, files_to_pack):
        tar_name = f"{dataset_name}_part{volume_num:03d}.tar.gz"
        tar_path = Path(target_dir) / tar_name
        print(f"Creating {tar_path} with {len(files_to_pack)} files...")
        
        with tarfile.open(tar_path, "w:gz") as tar:
            for f in files_to_pack:
                # Store relative path to source_path.parent.parent (project root)
                # to preserve the 'out/' directory structure
                arcname = f.relative_to(source_path.parent.parent)
                tar.add(f, arcname=arcname)
        
        print(f"Finished {tar_path} (Size: {tar_path.stat().st_size / (1024*1024):.2f} MB)")

    for f in all_files:
        f_size = f.stat().st_size
        
        if current_volume_size + f_size > max_size_bytes and current_files:
            create_tar(current_volume, current_files)
            current_volume += 1
            current_files = [f]
            current_volume_size = f_size
        else:
            current_files.append(f)
            current_volume_size += f_size
            
    if current_files:
        create_tar(current_volume, current_files)

    print(f"\nSuccessfully packed {dataset_name} into {current_volume} volumes in {target_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pack dataset from out/ into multi-volume tar.gz")
    parser.add_argument("dataset", help="Dataset folder name in out/ (e.g., vis512_relaxed)")
    parser.add_argument("--out-dir", default="out", help="Directory containing datasets")
    parser.add_argument("--target-dir", default="datasets", help="Where to save tar.gz files")
    parser.add_argument("--max-size", type=int, default=600, help="Max size per volume in MB")
    
    args = parser.parse_args()
    pack_dataset(args.dataset, args.out_dir, args.target_dir, args.max_size)
