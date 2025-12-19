#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-click release pipeline for NewtonRingsBench (publication-grade reproducibility).

This script seals the "release-grade reproducibility" loop by orchestrating:
  1) Dataset generation from a config (v3 recommended)
  2) Cross-track matrix views (raw2srgb + srgb2raw)
  3) Dataset checksums (v3-aware: images_raw/images_srgb/images_fft/sequences/views)
  4) Physics verification (image-based) on selected splits and tracks
  5) Physics report aggregation (CSV + montages) from verification outputs

It intentionally uses sys.executable for cross-platform consistency.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional


ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: List[str], cwd: Optional[Path] = None) -> None:
    print(f"[Run] {' '.join(cmd)}")
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    if p.returncode != 0:
        raise SystemExit(p.returncode)


def _read_manifest_splits(dataset_dir: Path) -> List[str]:
    mp = dataset_dir / "manifest.json"
    if mp.exists():
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            splits = list((m.get("splits", {}) or {}).keys())
            return [str(x) for x in splits]
        except Exception:
            pass
    # fallback
    labels = dataset_dir / "labels"
    if labels.exists():
        return sorted([p.stem for p in labels.glob("*.jsonl")])
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description="Release pipeline for NewtonRingsBench (dataset + views + checksums + physics_verify + report).")
    ap.add_argument("--config", type=str, required=True, help="Dataset YAML config path.")
    ap.add_argument("--workers", type=int, default=1, help="Parallel workers for dataset generation.")
    ap.add_argument("--output_dir", type=str, default=None, help="Override config output_dir.")
    ap.add_argument("--no_views", action="store_true", help="Skip creating cross-track protocol views.")
    ap.add_argument("--no_checksums", action="store_true", help="Skip checksums generation.")
    ap.add_argument("--no_physics", action="store_true", help="Skip physics verification + report.")
    ap.add_argument(
        "--physics_tracks",
        type=str,
        default="srgb,raw",
        help="Comma-separated tracks to verify in image mode: srgb,raw,image (default: srgb,raw).",
    )
    ap.add_argument(
        "--physics_splits",
        type=str,
        default="train,val,test_iid",
        help="Comma-separated splits to verify (default: train,val,test_iid).",
    )
    ap.add_argument("--physics_max_items", type=int, default=500, help="Max items per split to verify (default: 500).")
    ap.add_argument("--result_dir", type=str, default="result/release", help="Root dir for release artifacts (reports, checksum CSV, etc).")
    ap.add_argument("--overwrite_views", action="store_true", help="Overwrite existing views/ when regenerating.")
    args = ap.parse_args()

    cfg = Path(args.config)
    if not cfg.exists():
        raise FileNotFoundError(str(cfg))

    # 1) Generate dataset
    gen_cmd = [sys.executable, str(ROOT / "generate_dataset.py"), "--config", str(cfg), "--workers", str(int(args.workers))]
    if args.output_dir:
        gen_cmd += ["--output_dir", str(Path(args.output_dir))]
    _run(gen_cmd, cwd=ROOT)

    # Determine dataset_dir (from override or from resolved YAML)
    # We rely on the generator writing manifest.json into output_dir.
    dataset_dir = Path(args.output_dir) if args.output_dir else None
    if dataset_dir is None:
        # Read output_dir from config file (YAML) without importing project deps.
        import yaml  # type: ignore

        cfg_obj = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        dataset_dir = Path(cfg_obj["output_dir"])
    dataset_dir = dataset_dir.resolve()

    # 2) Cross-track matrix views
    if not bool(args.no_views):
        cmd = [sys.executable, str(ROOT / "tools" / "make_cross_track_matrix.py"), "--dataset_dir", str(dataset_dir)]
        if bool(args.overwrite_views):
            cmd.append("--overwrite")
        _run(cmd, cwd=ROOT)

    # 3) Checksums (v3-aware)
    if not bool(args.no_checksums):
        checksums_json = dataset_dir / "checksums.json"
        _run([sys.executable, str(ROOT / "tools" / "checksum.py"), "--dataset_dir", str(dataset_dir), "--output", str(checksums_json)], cwd=ROOT)
        # export CSVs under result_dir/checksum/<dataset_name>
        result_dir = Path(args.result_dir).resolve()
        _run([sys.executable, str(ROOT / "tools" / "checksum.py"), "--dataset_dir", str(dataset_dir), "--verify", str(checksums_json), "--result_dir", str(result_dir / "checksum")], cwd=ROOT)

    # 4) Physics verification + 5) report
    if not bool(args.no_physics):
        splits = [s.strip() for s in str(args.physics_splits).split(",") if s.strip()]
        tracks = [t.strip() for t in str(args.physics_tracks).split(",") if t.strip()]
        all_splits = set(_read_manifest_splits(dataset_dir))
        splits = [s for s in splits if s in all_splits] if all_splits else splits

        for sp in splits:
            labels_path = dataset_dir / "labels" / f"{sp}.jsonl"
            if not labels_path.exists():
                continue
            for tr in tracks:
                _run(
                    [
                        sys.executable,
                        str(ROOT / "verify_physics.py"),
                        "--labels",
                        str(labels_path),
                        "--mode",
                        "image",
                        "--track",
                        str(tr),
                        "--max_items",
                        str(int(args.physics_max_items)),
                    ],
                    cwd=ROOT,
                )

        result_dir = Path(args.result_dir).resolve()
        _run(
            [
                sys.executable,
                str(ROOT / "tools" / "physics_report.py"),
                "--datasets",
                str(dataset_dir),
                "--splits",
                *splits,
                "--mode",
                "image",
                "--result_dir",
                str(result_dir / "physics_report"),
            ],
            cwd=ROOT,
        )

    print(f"[OK] Release pipeline completed for dataset: {str(dataset_dir).replace('\\', '/')}")


if __name__ == "__main__":
    main()

