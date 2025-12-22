#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pack ANY folder into tar shards (optionally gzip-compressed).

This is a general-purpose folder packer:
- Input: an arbitrary directory tree (images/labels/configs/... anything)
- Output: a packed directory with a small number of shard files:
    packed_dir/
      shards/shard-00000.tar(.gz)
      shards/shard-00001.tar(.gz)
      index.jsonl
      packed_manifest.json

Default behavior:
- Pack CURRENT directory (.)
- gzip compress shards (.tar.gz)
- split shards by size (~800MB each, best-effort)

Usage:
  # Pack current directory (recommended: run inside dataset folder)
  python tools/zip_datasets.py

  # Pack a specific folder
  python tools/zip_datasets.py --data_dir out/vis512_v4_publication_mini

  # Pack specific subdirectories separately (e.g., for Hugging Face upload)
  python tools/zip_datasets.py --data_dir out/vis512_v4_publication_mini \
    --pack_subdirs images_raw images_srgb images_fft_phy

  # Change shard size and disable compression
  python tools/zip_datasets.py --max_shard_mb 400 --compression none

Author: Anonymous
License: MIT
"""

import argparse
import json
import os
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _iter_files(root: Path, exclude_dirs: Set[Path]) -> Iterable[Path]:
    """
    Yield regular files under root recursively, deterministic order.
    Symlinks are skipped for safety.
    """
    root = root.resolve()
    ex = {p.resolve() for p in exclude_dirs}
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath).resolve()
        # prune excluded directories
        dirnames[:] = [n for n in sorted(dirnames) if (d / n).resolve() not in ex]
        for fn in sorted(filenames):
            p = (d / fn)
            try:
                if p.is_symlink():
                    continue
                if p.is_file():
                    yield p
            except OSError:
                # best-effort: skip problematic entries
                continue


def _rel_arcname(root: Path, file_path: Path) -> str:
    rel = file_path.resolve().relative_to(root.resolve())
    return str(rel).replace("\\", "/")


def pack_folder_to_shards(
    input_dir: Path,
    packed_dir: Path,
    max_shard_mb: int = 800,
    compression: str = "gz",
    delete_source: bool = False,
) -> Path:
    """
    Pack an arbitrary folder into shard files.

    Args:
        input_dir: Directory to pack (recursively).
        packed_dir: Output directory containing shards + metadata.
        max_shard_mb: Best-effort shard size in MB. Use 0 to disable splitting.
        compression: "gz" or "none".
        delete_source: If True, delete input_dir after packing (dangerous).
    """
    input_dir = Path(input_dir).resolve()
    packed_dir = Path(packed_dir).resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Fresh output dir (avoid mixing old shards)
    if packed_dir.exists():
        shutil.rmtree(packed_dir)
    _ensure_dir(packed_dir)

    shards_dir = _ensure_dir(packed_dir / "shards")
    shard_ext = ".tar.gz" if str(compression).lower() == "gz" else ".tar"
    mode = "w:gz" if str(compression).lower() == "gz" else "w"

    max_bytes = int(max_shard_mb) * 1024 * 1024 if int(max_shard_mb) > 0 else 0

    shard_idx = -1
    tar_path: Optional[Path] = None
    tar: Optional[tarfile.TarFile] = None

    def _open_new_shard() -> Tuple[Path, tarfile.TarFile]:
        nonlocal shard_idx, tar_path, tar
        if tar is not None:
            tar.close()
        shard_idx += 1
        tar_path = shards_dir / f"shard-{shard_idx:05d}{shard_ext}"
        tar = tarfile.open(tar_path, mode=mode)
        return tar_path, tar

    index_path = packed_dir / "index.jsonl"
    if index_path.exists():
        index_path.unlink()

    # IMPORTANT: avoid packing output into itself if user points out_dir inside input_dir
    exclude_dirs: Set[Path] = set()
    try:
        if packed_dir.is_relative_to(input_dir):
            exclude_dirs.add(packed_dir)
    except AttributeError:
        # Python <3.9 doesn't have Path.is_relative_to; this repo requires 3.9+ but keep safe
        if str(packed_dir).startswith(str(input_dir)):
            exclude_dirs.add(packed_dir)

    total_files = 0
    total_bytes = 0
    _open_new_shard()
    assert tar is not None and tar_path is not None

    with index_path.open("w", encoding="utf-8") as idx_f:
        for fp in _iter_files(input_dir, exclude_dirs=exclude_dirs):
            arc = _rel_arcname(input_dir, fp)
            tar.add(fp, arcname=arc, recursive=False)

            sz = 0
            try:
                sz = int(fp.stat().st_size)
            except OSError:
                pass

            total_files += 1
            total_bytes += sz

            idx_f.write(json.dumps({
                "path": arc,
                "size": sz,
                "shard": str(tar_path.relative_to(packed_dir)).replace("\\", "/"),
            }, ensure_ascii=False) + "\n")

            if max_bytes > 0:
                try:
                    if tar_path.exists() and tar_path.stat().st_size >= max_bytes:
                        _open_new_shard()
                except OSError:
                    pass

    if tar is not None:
        tar.close()

    packed_manifest = {
        "source_dir": str(input_dir).replace("\\", "/"),
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "format": "tar_shards_v2_folder",
        "compression": str(compression).lower(),
        "max_shard_mb": int(max_shard_mb),
        "num_shards": int(shard_idx + 1),
        "num_files": int(total_files),
        "total_input_bytes": int(total_bytes),
        "index": "index.jsonl",
        "shards_dir": "shards",
    }
    (packed_dir / "packed_manifest.json").write_text(
        json.dumps(packed_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if delete_source:
        shutil.rmtree(input_dir)

    return packed_dir


def pack_subdirs_separately(
    base_dir: Path,
    subdirs: List[str],
    out_base: Path,
    max_shard_mb: int = 800,
    compression: str = "gz",
    delete_source: bool = False,
) -> List[Path]:
    """
    Pack multiple subdirectories separately, each into its own packed folder.
    
    Args:
        base_dir: Base directory containing subdirectories to pack
        subdirs: List of subdirectory names to pack (e.g., ["images_raw", "images_srgb"])
        out_base: Base output directory (each subdir will be packed to out_base/<subdir_name>)
        max_shard_mb: Shard size limit
        compression: "gz" or "none"
        delete_source: Whether to delete source after packing
    
    Returns:
        List of packed directory paths
    """
    base_dir = Path(base_dir).resolve()
    out_base = Path(out_base).resolve()
    _ensure_dir(out_base)
    
    packed_dirs = []
    for subdir_name in subdirs:
        subdir_path = base_dir / subdir_name
        if not subdir_path.exists() or not subdir_path.is_dir():
            print(f"[WARN] Subdirectory not found: {subdir_path}, skipping...")
            continue
        
        packed_dir = out_base / subdir_name
        print(f"[PACK] Packing {subdir_path} -> {packed_dir}")
        pack_folder_to_shards(
            input_dir=subdir_path,
            packed_dir=packed_dir,
            max_shard_mb=max_shard_mb,
            compression=compression,
            delete_source=delete_source,
        )
        packed_dirs.append(packed_dir)
    
    return packed_dirs


def main():
    parser = argparse.ArgumentParser(description="Pack a folder into tar shards (binary)")
    parser.add_argument(
        "--data_dir", type=str, default=".",
        help=(
            "Input directory to pack (default: current directory). "
            "The folder can contain anything; it will be packed recursively."
        )
    )
    parser.add_argument(
        "--out_dir", type=str, default=None,
        help="Output directory for packed result (default: <data_dir_parent>/_packed/<data_dir_name>)."
    )
    parser.add_argument(
        "--max_shard_mb", type=int, default=800,
        help=(
            "Rotate shard when tar size exceeds this MB (best-effort). "
            "Use 0 to disable. Default: 800."
        )
    )
    parser.add_argument(
        "--compression", type=str, default="gz", choices=["none", "gz"],
        help="Shard compression: none (.tar) or gz (.tar.gz). Default: gz."
    )
    parser.add_argument(
        "--delete_source", action="store_true",
        help="After packing, delete the input directory to save disk space (DANGEROUS)."
    )
    parser.add_argument(
        "--pack_subdirs", type=str, nargs="+", default=None,
        help=(
            "Pack specific subdirectories separately (e.g., --pack_subdirs images_raw images_srgb images_fft_phy). "
            "Each subdirectory will be packed into its own folder in _packed/. "
            "If not specified, packs the entire data_dir."
        )
    )
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir).resolve()
    
    # If --pack_subdirs is specified, pack each subdirectory separately
    if args.pack_subdirs:
        if args.out_dir is not None:
            out_base = Path(args.out_dir).resolve()
        else:
            # Default: _packed/<data_dir_name>
            name = data_dir.name if data_dir.name not in {"", ".", ".."} else data_dir.resolve().name
            out_base = (data_dir.parent / "_packed" / name).resolve()
        
        print(f"[PACK] Packing subdirectories separately: {args.pack_subdirs}")
        packed_dirs = pack_subdirs_separately(
            base_dir=data_dir,
            subdirs=args.pack_subdirs,
            out_base=out_base,
            max_shard_mb=int(args.max_shard_mb),
            compression=str(args.compression).lower(),
            delete_source=bool(args.delete_source),
        )
        print(f"[PACK] Completed! Packed {len(packed_dirs)} subdirectories to {out_base}")
        return
    
    # Original behavior: pack entire directory
    if args.out_dir is not None:
        packed_dir = Path(args.out_dir).resolve()
    else:
        # Default: sibling _packed/<folder_name>
        name = data_dir.name if data_dir.name not in {"", ".", ".."} else data_dir.resolve().name
        packed_dir = (data_dir.parent / "_packed" / name).resolve()

    print(f"[PACK] Packing folder {data_dir} -> {packed_dir}")
    pack_folder_to_shards(
        input_dir=data_dir,
        packed_dir=packed_dir,
        max_shard_mb=int(args.max_shard_mb),
        compression=str(args.compression).lower(),
        delete_source=bool(args.delete_source),
    )


if __name__ == "__main__":
    main()


