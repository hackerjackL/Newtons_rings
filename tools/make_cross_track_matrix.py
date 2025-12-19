#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create a full cross-track matrix of protocol views for an existing v3 dataset.

This tool "seals" the cross-track benchmark axis by materializing BOTH directions:
  - raw2srgb: train/val use RAW, all test* use sRGB
  - srgb2raw: train/val use sRGB, all test* use RAW

Unlike older hard-coded split mappings, this script is taxonomy-tree friendly:
any split other than (train,val) is treated as test-side.

Outputs:
  DATASET_DIR/views/raw2srgb/labels/*.jsonl
  DATASET_DIR/views/srgb2raw/labels/*.jsonl

It delegates label rewriting to tools/make_protocol_view.py for single-source-of-truth.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


def _run(cmd: List[str]) -> None:
    p = subprocess.run(cmd, check=False)
    if p.returncode != 0:
        raise SystemExit(p.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Create cross-track protocol view matrix (raw2srgb + srgb2raw).")
    ap.add_argument("--dataset_dir", type=str, required=True, help="Existing dataset directory (contains labels/).")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing view directories by re-running make_protocol_view (best-effort).",
    )
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if not (dataset_dir / "labels").exists():
        raise FileNotFoundError(f"labels/ not found under: {dataset_dir}")

    # tools/make_protocol_view.py always overwrites view label files (by design).
    # For overwrite control, we only gate at the directory level.
    views = [("raw2srgb", "raw2srgb"), ("srgb2raw", "srgb2raw")]
    for name, preset in views:
        out_dir = dataset_dir / "views" / name
        if out_dir.exists() and not bool(args.overwrite):
            print(f"[Skip] view exists: {out_dir}  (use --overwrite to regenerate)")
            continue

        cmd = [
            sys.executable,
            str((Path(__file__).resolve().parent / "make_protocol_view.py")),
            "--dataset_dir",
            str(dataset_dir),
            "--name",
            name,
            "--preset",
            preset,
        ]
        print(f"[Run] {' '.join(cmd)}")
        _run(cmd)

    print("[OK] Cross-track matrix views are ready under: views/raw2srgb and views/srgb2raw")


if __name__ == "__main__":
    main()

