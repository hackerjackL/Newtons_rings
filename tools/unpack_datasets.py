import os
import tarfile
import argparse
from pathlib import Path
import glob

def unpack_datasets(source_dir="datasets", target_dir="."):
    """
    Unpack multi-volume tar.gz files from source_dir into target_dir.
    """
    source_path = Path(source_dir)
    if not source_path.exists():
        print(f"Error: Source directory {source_path} does not exist.")
        return

    # Find all .tar.gz files
    tar_files = sorted(glob.glob(str(source_path / "*.tar.gz")))
    
    if not tar_files:
        print(f"No .tar.gz files found in {source_dir}")
        return

    print(f"Found {len(tar_files)} tarball(s) in {source_dir}")
    
    for tar_file in tar_files:
        print(f"Extracting {tar_file}...")
        try:
            with tarfile.open(tar_file, "r:gz") as tar:
                tar.extractall(path=target_dir)
            print(f"Successfully extracted {os.path.basename(tar_file)}")
        except Exception as e:
            print(f"Error extracting {tar_file}: {e}")

    print(f"\nAll datasets from {source_dir} have been extracted to {target_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unpack multi-volume tar.gz datasets")
    parser.add_argument("--source-dir", default="datasets", help="Directory containing tar.gz files")
    parser.add_argument("--target-dir", default=".", help="Target directory for extraction (default is project root)")
    
    args = parser.parse_args()
    unpack_datasets(args.source_dir, args.target_dir)
