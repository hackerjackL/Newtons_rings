#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""\
Unpack tar shards into normal files.

This is the inverse of tools/upload_hf.py "folder pack" mode:

Packed folder layout:
  packed_dir/
    shards/*.tar(.gz)
    index.jsonl            (optional)
    packed_manifest.json   (optional)

This script always performs FULL extraction:
- It will extract every shard found under packed_dir/shards/ (or packed_dir itself)
- It will write every file contained in the tar archives to out_dir
  (skipping unsafe paths and link entries for security)

Typical usage:
  python tools/unpack_shards.py --packed_dir out/_packed/big_vis512_real_lambda_20k

Author: Anonymous
License: MIT
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
from pathlib import Path
from typing import Iterable, List, Tuple


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe_join(root: Path, rel_posix: str) -> Path:
    # Prevent path traversal; accept only relative POSIX-like paths.
    rp = Path(rel_posix)
    if rp.is_absolute() or ".." in rp.parts:
        raise ValueError(f"Unsafe path in shard: {rel_posix}")
    return root / rp


def _copy_metadata_tree(packed_dir: Path, out_dir: Path) -> None:
    """
    Copy all non-shard files/dirs from packed_dir to out_dir.

    We intentionally skip the high-cardinality 'shards/' directory. This makes the
    extracted folder self-contained for downstream scripts (labels/index/config/manifest),
    without duplicating the tar blobs.
    """
    packed_dir = Path(packed_dir)
    out_dir = Path(out_dir)
    if packed_dir.resolve() == out_dir.resolve():
        # in-place materialization; nothing to copy
        return

    for item in packed_dir.iterdir():
        name = item.name
        if name == "shards":
            continue

        dst = out_dir / name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            _ensure_dir(dst.parent)
            shutil.copy2(item, dst)


def _extract_all_members(
    tar_path: Path,
    out_dir: Path,
    overwrite: bool,
) -> Tuple[int, int, int]:
    """Extract ALL member paths from a tar(.gz)."""
    extracted = 0
    skipped_existing = 0
    skipped_unsafe = 0

    # Use auto-detection for .tar / .tar.gz / .tgz, etc.
    with tarfile.open(tar_path, mode="r:*") as tf:
        for ti in tf.getmembers():
            arcname = str(ti.name)
            try:
                out_path = _safe_join(out_dir, arcname)
            except ValueError:
                skipped_unsafe += 1
                continue

            # Skip symlinks/hardlinks for safety (avoid writing outside out_dir)
            if ti.issym() or ti.islnk():
                skipped_unsafe += 1
                continue

            if out_path.exists():
                if not overwrite:
                    skipped_existing += 1
                    continue

            if ti.isdir():
                _ensure_dir(out_path)
                extracted += 1
                continue

            _ensure_dir(out_path.parent)
            f = tf.extractfile(ti)
            if f is None:
                skipped_unsafe += 1
                continue
            with f, out_path.open("wb") as w:
                w.write(f.read())
            extracted += 1

    return extracted, skipped_existing, skipped_unsafe


def _iter_shard_files(packed_dir: Path) -> List[Path]:
    packed_dir = Path(packed_dir)
    shards_dir = packed_dir / "shards"
    if shards_dir.exists() and shards_dir.is_dir():
        # our folder-packer layout
        tars = sorted(shards_dir.glob("**/*.tar*"), key=lambda p: str(p))
    else:
        # fallback: user points directly to a folder containing tar shards
        tars = sorted(packed_dir.glob("**/*.tar*"), key=lambda p: str(p))
    # filter out directories and obvious non-tar false positives
    out: List[Path] = []
    for p in tars:
        if p.is_file():
            out.append(p)
    return out


def unpack_all(
    packed_dir: Path,
    out_dir: Path,
    copy_metadata: bool,
    overwrite: bool,
) -> None:
    packed_dir = Path(packed_dir)
    out_dir = Path(out_dir)

    if copy_metadata:
        _copy_metadata_tree(packed_dir, out_dir)

    shard_files = _iter_shard_files(packed_dir)
    if not shard_files:
        raise FileNotFoundError(f"No shard tar files found under: {packed_dir}")

    print(f"[UNPACK] packed_dir={packed_dir}")
    print(f"[UNPACK] out_dir={out_dir}")
    print(f"[UNPACK] shards={len(shard_files)}  overwrite={bool(overwrite)}")

    extracted = 0
    skipped = 0
    unsafe = 0

    # Extract shard by shard
    for shard_path in shard_files:
        if not shard_path.exists():
            raise FileNotFoundError(f"Shard file not found: {shard_path}")
        m_ex, m_sk, m_un = _extract_all_members(shard_path, out_dir=out_dir, overwrite=overwrite)
        extracted += m_ex
        skipped += m_sk
        unsafe += m_un

    print(f"[UNPACK] done. extracted={extracted} skipped_existing={skipped} skipped_unsafe={unsafe}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unpack tar shards into normal files (full extraction)")
    parser.add_argument(
        "--packed_dir", type=str, required=True,
        help="Path to a packed directory (contains shards/ or tar files)."
    )
    parser.add_argument(
        "--out_dir", type=str, default=None,
        help="Where to write extracted files. Default: same as packed_dir (materialize in-place)."
    )
    parser.add_argument(
        "--no_copy_metadata", action="store_true",
        help="Do not copy non-shard metadata files/dirs into out_dir (default copies everything except shards/)."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing extracted files (default: skip existing)."
    )

    args = parser.parse_args()

    packed_dir = Path(args.packed_dir)
    out_dir = Path(args.out_dir) if args.out_dir else packed_dir

    unpack_all(
        packed_dir=packed_dir,
        out_dir=out_dir,
        copy_metadata=(not bool(args.no_copy_metadata)),
        overwrite=bool(args.overwrite),
    )


if __name__ == "__main__":
    main()


