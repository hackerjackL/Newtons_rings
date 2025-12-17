#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Upload Newton's Rings Benchmark to HuggingFace Hub

Usage:
    python tools/upload_hf.py --repo_id your-username/NewtonRingsBench --data_dir out/vis512_narrowband
    
    # Upload all configs
    python tools/upload_hf.py --repo_id your-username/NewtonRingsBench --data_dir out/ --all_configs

Author: Anonymous
License: MIT
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def upload_dataset(
    repo_id: str,
    data_dir: Path,
    private: bool = False,
):
    """Upload a dataset directory to HuggingFace Hub."""
    api = HfApi()
    
    # Create repo if not exists
    try:
        create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=private,
            exist_ok=True,
        )
        print(f"[HF] Repository created/exists: https://huggingface.co/datasets/{repo_id}")
    except Exception as e:
        print(f"[HF] Note: {e}")
    
    # Upload folder
    print(f"[HF] Uploading {data_dir} to {repo_id}...")
    print("[HF] This may take a while for large datasets...")
    
    api.upload_folder(
        folder_path=str(data_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload Newton's Rings Benchmark dataset",
    )
    
    print(f"[HF] Done! Dataset available at: https://huggingface.co/datasets/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Upload dataset to HuggingFace Hub")
    parser.add_argument(
        "--repo_id", type=str, required=True,
        help="HuggingFace repo ID (e.g., your-username/NewtonRingsBench)"
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--private", action="store_true",
        help="Make the dataset private"
    )
    parser.add_argument(
        "--all_configs", action="store_true",
        help="Upload all config subdirectories separately"
    )
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    
    if args.all_configs:
        # Upload each subdirectory as separate dataset
        configs = ["vis512_narrowband", "vis512_monochrome", "vis512_white", "vis512_ood"]
        for cfg in configs:
            cfg_dir = data_dir / cfg
            if cfg_dir.exists():
                repo_id = f"{args.repo_id}-{cfg.replace('vis512_', '').capitalize()}"
                upload_dataset(repo_id, cfg_dir, private=args.private)
    else:
        upload_dataset(args.repo_id, data_dir, private=args.private)


if __name__ == "__main__":
    main()

