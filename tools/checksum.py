#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset Checksum and Versioning Tool

Computes SHA256 checksums for dataset files to ensure reproducibility
and data integrity across different environments.

Usage:
    python tools/checksum.py --dataset_dir out/dataset --output checksums.json
    python tools/checksum.py --dataset_dir out/dataset --verify checksums.json

Output format:
{
    "version": "1.0.0",
    "created": "2025-01-01T00:00:00Z",
    "dataset_dir": "out/dataset",
    "files": {
        "labels/train.jsonl": "sha256:abc123...",
        "images/train/000001.png": "sha256:def456...",
        ...
    },
    "summary": {
        "total_files": 1234,
        "total_bytes": 567890123
    }
}

Author: Anonymous
License: MIT
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm


def _compute_sha256(path: Path) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def _collect_files(
    dataset_dir: Path,
    include_patterns: Optional[List[str]] = None
) -> List[Path]:
    """
    Collect all files in dataset directory.
    
    Default patterns:
    - labels/*.jsonl
    - images/**/*.png
    - *.yaml, *.json (config files)
    """
    if include_patterns is None:
        include_patterns = [
            "labels/*.jsonl",
            "images/**/*.png",
            "*.yaml",
            "*.json",
        ]
    
    files = []
    for pattern in include_patterns:
        files.extend(dataset_dir.glob(pattern))
    
    # Sort for deterministic ordering
    files = sorted(set(files))
    return files


def generate_checksums(
    dataset_dir: Path,
    output_path: Optional[Path] = None,
    include_images: bool = True,
) -> Dict:
    """
    Generate checksums for all dataset files.
    
    Args:
        dataset_dir: Path to dataset directory
        output_path: Optional path to save checksum JSON
        include_images: Whether to include image files (slower but complete)
    
    Returns:
        Checksum dictionary
    """
    patterns = ["labels/*.jsonl", "*.yaml", "*.json"]
    if include_images:
        patterns.append("images/**/*.png")
    
    files = _collect_files(dataset_dir, patterns)
    
    checksums: Dict[str, str] = {}
    total_bytes = 0
    
    for f in tqdm(files, desc="Computing checksums"):
        rel_path = f.relative_to(dataset_dir)
        checksums[str(rel_path).replace("\\", "/")] = _compute_sha256(f)
        total_bytes += f.stat().st_size
    
    result = {
        "version": "1.0.0",
        "created": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir).replace("\\", "/"),
        "files": checksums,
        "summary": {
            "total_files": len(checksums),
            "total_bytes": total_bytes,
        }
    }
    
    if output_path:
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        print(f"[Checksum] Saved to {output_path}")
        print(f"[Checksum] {len(checksums)} files, {total_bytes / 1e6:.2f} MB")
    
    return result


def verify_checksums(
    dataset_dir: Path,
    checksum_path: Path,
) -> bool:
    """
    Verify dataset files against saved checksums.
    
    Returns:
        True if all checksums match, False otherwise
    """
    with checksum_path.open("r", encoding="utf-8") as f:
        expected = json.load(f)
    
    expected_files = expected.get("files", {})
    
    mismatches = []
    missing = []
    
    for rel_path, expected_hash in tqdm(expected_files.items(), desc="Verifying"):
        file_path = dataset_dir / rel_path
        
        if not file_path.exists():
            missing.append(rel_path)
            continue
        
        actual_hash = _compute_sha256(file_path)
        if actual_hash != expected_hash:
            mismatches.append((rel_path, expected_hash, actual_hash))
    
    # Report results
    if missing:
        print(f"[Checksum] MISSING: {len(missing)} files")
        for p in missing[:5]:
            print(f"  - {p}")
        if len(missing) > 5:
            print(f"  ... and {len(missing) - 5} more")
    
    if mismatches:
        print(f"[Checksum] MISMATCH: {len(mismatches)} files")
        for p, exp, act in mismatches[:5]:
            print(f"  - {p}")
            print(f"    expected: {exp}")
            print(f"    actual:   {act}")
        if len(mismatches) > 5:
            print(f"  ... and {len(mismatches) - 5} more")
    
    if not missing and not mismatches:
        print(f"[Checksum] VERIFIED: {len(expected_files)} files OK")
        return True
    
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Dataset Checksum and Versioning Tool"
    )
    parser.add_argument(
        "--dataset_dir", type=str, required=True,
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for checksums JSON (generate mode)"
    )
    parser.add_argument(
        "--verify", type=str, default=None,
        help="Path to checksums JSON to verify against"
    )
    parser.add_argument(
        "--no-images", action="store_true",
        help="Skip image files (faster, labels-only verification)"
    )
    args = parser.parse_args()
    
    dataset_dir = Path(args.dataset_dir)
    
    if args.verify:
        # Verification mode
        success = verify_checksums(dataset_dir, Path(args.verify))
        raise SystemExit(0 if success else 1)
    else:
        # Generation mode
        output_path = Path(args.output) if args.output else (dataset_dir / "checksums.json")
        generate_checksums(
            dataset_dir,
            output_path=output_path,
            include_images=not args.no_images,
        )


if __name__ == "__main__":
    main()

