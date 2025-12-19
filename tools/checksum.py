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
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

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
    
    Default patterns (v3-aware):
    - labels/*.jsonl
    - images/**/*.png (legacy)
    - images_raw/**/*.png, images_srgb/**/*.png, images_fft/**/*.png
    - sequences_raw/**/*.png, sequences_srgb/**/*.png
    - views/**/*.jsonl, views/**/*.json (protocol views)
    - *.yaml, *.json (root config/manifest files)
    """
    if include_patterns is None:
        include_patterns = [
            "labels/*.jsonl",
            # Legacy single-track output
            "images/**/*.png",
            # v3 multi-track outputs
            "images_raw/**/*.png",
            "images_srgb/**/*.png",
            "images_fft/**/*.png",
            # v3 sequences (optional)
            "sequences_raw/**/*.png",
            "sequences_srgb/**/*.png",
            # v3 protocol views (labels + manifests)
            "views/**/*.jsonl",
            "views/**/*.json",
            "*.yaml",
            "*.json",
        ]
    
    files = []
    for pattern in include_patterns:
        files.extend(dataset_dir.glob(pattern))
    
    # Sort for deterministic ordering
    files = sorted(set(files))
    return files


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _as_posix(p: Path) -> str:
    return str(p).replace("\\", "/")


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    _ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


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
    patterns = [
        "labels/*.jsonl",
        "views/**/*.jsonl",
        "views/**/*.json",
        "*.yaml",
        "*.json",
    ]
    if include_images:
        patterns.extend(
            [
                "images/**/*.png",
                "images_raw/**/*.png",
                "images_srgb/**/*.png",
                "images_fft/**/*.png",
                "sequences_raw/**/*.png",
                "sequences_srgb/**/*.png",
            ]
        )
    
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
        "include_images": bool(include_images),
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


def verify_checksums_detailed(
    dataset_dir: Path,
    checksum_path: Path,
    include_images_scan: Optional[bool] = None,
    progress: bool = True,
) -> Dict[str, Any]:
    """
    Verify dataset files against saved checksums and return detailed results.

    Returns:
        Dict with keys:
          - expected: parsed checksum JSON
          - missing: list[str]
          - mismatches: list[tuple(rel_path, expected_hash, actual_hash)]
          - extra: list[str] (files present but not in expected list)
          - ok_count: int (expected files that match)
    """
    with checksum_path.open("r", encoding="utf-8") as f:
        expected = json.load(f)

    expected_files: Dict[str, str] = dict(expected.get("files", {}))

    # Decide scanning policy for "extra" detection
    if include_images_scan is None:
        include_images_scan = bool(expected.get("include_images", True))

    patterns = [
        "labels/*.jsonl",
        "views/**/*.jsonl",
        "views/**/*.json",
        "*.yaml",
        "*.json",
    ]
    if include_images_scan:
        patterns.extend(
            [
                "images/**/*.png",
                "images_raw/**/*.png",
                "images_srgb/**/*.png",
                "images_fft/**/*.png",
                "sequences_raw/**/*.png",
                "sequences_srgb/**/*.png",
            ]
        )

    scanned_files = _collect_files(dataset_dir, patterns)
    scanned_rel = {str(p.relative_to(dataset_dir)).replace("\\", "/") for p in scanned_files}

    mismatches: List[Tuple[str, str, str]] = []
    missing: List[str] = []
    ok_count = 0
    actual_hashes: Dict[str, str] = {}

    it = expected_files.items()
    if progress:
        it = tqdm(it, total=len(expected_files), desc="Verifying")

    for rel_path, expected_hash in it:
        file_path = dataset_dir / rel_path

        if not file_path.exists():
            missing.append(rel_path)
            continue

        actual_hash = _compute_sha256(file_path)
        actual_hashes[rel_path] = actual_hash
        if actual_hash != expected_hash:
            mismatches.append((rel_path, expected_hash, actual_hash))
        else:
            ok_count += 1

    extra = sorted(scanned_rel.difference(expected_files.keys()))
    extra_hashes: Dict[str, str] = {}
    for rel_path in extra:
        fp = dataset_dir / rel_path
        if fp.exists():
            extra_hashes[rel_path] = _compute_sha256(fp)

    return {
        "expected": expected,
        "missing": missing,
        "mismatches": mismatches,
        "extra": extra,
        "actual_hashes": actual_hashes,
        "extra_hashes": extra_hashes,
        "ok_count": int(ok_count),
        "expected_total": int(len(expected_files)),
        "scan_include_images": bool(include_images_scan),
    }


def export_checksums_csv(
    dataset_dir: Path,
    checksums_json: Path,
    result_dir: Path,
    include_images: bool,
) -> None:
    """
    Export CSV listings for generated checksums JSON.

    Writes:
      result_dir/<dataset_name>/checksums_listing(.csv|_no_images.csv)
    """
    payload = json.loads(checksums_json.read_text(encoding="utf-8"))
    files = dict(payload.get("files", {}))

    out_dir = result_dir / dataset_dir.name
    _ensure_dir(out_dir)

    rows: List[Dict[str, Any]] = []
    for rel, h in files.items():
        fp = dataset_dir / rel
        st = fp.stat() if fp.exists() else None
        rows.append(
            {
                "rel_path": rel,
                "sha256": h,
                "size_bytes": (st.st_size if st else ""),
                "mtime": (datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat() if st else ""),
                "abs_path": (_as_posix(fp.resolve()) if fp.exists() else _as_posix(fp)),
            }
        )

    _write_csv(
        out_dir / ("checksums_listing_no_images.csv" if not include_images else "checksums_listing.csv"),
        ["rel_path", "sha256", "size_bytes", "mtime", "abs_path"],
        rows,
    )


def export_verify_csv(
    dataset_dir: Path,
    checksums_json: Path,
    result_dir: Path,
) -> None:
    """
    Verify checksums and export CSV status tables.

    Writes:
      result_dir/<dataset_name>/checksums_verify.csv
      result_dir/<dataset_name>/checksums_verify_summary.csv
    """
    out_dir = result_dir / dataset_dir.name
    _ensure_dir(out_dir)

    detail = verify_checksums_detailed(dataset_dir, checksums_json, include_images_scan=None, progress=True)
    expected = detail["expected"]
    missing = set(detail["missing"])
    mismatch_map = {p: (exp, act) for (p, exp, act) in detail["mismatches"]}
    extra = set(detail["extra"])
    actual_hashes = dict(detail.get("actual_hashes", {}))
    extra_hashes = dict(detail.get("extra_hashes", {}))

    rows: List[Dict[str, Any]] = []

    for rel, exp_hash in dict(expected.get("files", {})).items():
        fp = dataset_dir / rel
        if rel in missing:
            rows.append(
                {
                    "status": "missing",
                    "rel_path": rel,
                    "expected_sha256": exp_hash,
                    "actual_sha256": "",
                    "size_bytes": "",
                    "mtime": "",
                    "abs_path": _as_posix(fp),
                }
            )
            continue

        st = fp.stat() if fp.exists() else None
        if rel in mismatch_map:
            exp, act = mismatch_map[rel]
            rows.append(
                {
                    "status": "mismatch",
                    "rel_path": rel,
                    "expected_sha256": exp,
                    "actual_sha256": act,
                    "size_bytes": (st.st_size if st else ""),
                    "mtime": (datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat() if st else ""),
                    "abs_path": (_as_posix(fp.resolve()) if fp.exists() else _as_posix(fp)),
                }
            )
        else:
            rows.append(
                {
                    "status": "ok",
                    "rel_path": rel,
                    "expected_sha256": exp_hash,
                    "actual_sha256": actual_hashes.get(rel, ""),
                    "size_bytes": (st.st_size if st else ""),
                    "mtime": (datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat() if st else ""),
                    "abs_path": (_as_posix(fp.resolve()) if fp.exists() else _as_posix(fp)),
                }
            )

    for rel in sorted(extra):
        fp = dataset_dir / rel
        st = fp.stat() if fp.exists() else None
        rows.append(
            {
                "status": "extra",
                "rel_path": rel,
                "expected_sha256": "",
                "actual_sha256": extra_hashes.get(rel, ""),
                "size_bytes": (st.st_size if st else ""),
                "mtime": (datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat() if st else ""),
                "abs_path": (_as_posix(fp.resolve()) if fp.exists() else _as_posix(fp)),
            }
        )

    prio = {"mismatch": 0, "missing": 1, "extra": 2, "ok": 3}
    rows.sort(key=lambda r: (prio.get(str(r["status"]), 9), str(r["rel_path"])))

    _write_csv(
        out_dir / "checksums_verify.csv",
        ["status", "rel_path", "expected_sha256", "actual_sha256", "size_bytes", "mtime", "abs_path"],
        rows,
    )

    n_total = len(rows)
    n_ok = sum(1 for r in rows if r["status"] == "ok")
    n_mis = sum(1 for r in rows if r["status"] == "mismatch")
    n_missing = sum(1 for r in rows if r["status"] == "missing")
    n_extra = sum(1 for r in rows if r["status"] == "extra")
    _write_csv(
        out_dir / "checksums_verify_summary.csv",
        ["dataset", "checksums_json", "total_rows", "ok", "mismatch", "missing", "extra", "include_images"],
        [
            {
                "dataset": _as_posix(dataset_dir),
                "checksums_json": _as_posix(checksums_json),
                "total_rows": n_total,
                "ok": n_ok,
                "mismatch": n_mis,
                "missing": n_missing,
                "extra": n_extra,
                "include_images": expected.get("include_images", ""),
            }
        ],
    )


def verify_checksums(
    dataset_dir: Path,
    checksum_path: Path,
) -> bool:
    """
    Verify dataset files against saved checksums.
    
    Returns:
        True if all checksums match, False otherwise
    """
    res = verify_checksums_detailed(dataset_dir, checksum_path, include_images_scan=None, progress=True)
    missing = res["missing"]
    mismatches = res["mismatches"]
    expected_files = res["expected"].get("files", {})
    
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
        "--dataset_dir", type=str, default=None,
        help="Path to dataset directory (single dataset)."
    )
    parser.add_argument(
        "--datasets", nargs="+", default=None,
        help="Multiple dataset directories (batch mode)."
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
    parser.add_argument(
        "--result_dir", type=str, default=None,
        help="If set, export CSV reports under this directory (e.g., result/checksum)."
    )
    args = parser.parse_args()

    if args.datasets is None and args.dataset_dir is None:
        raise SystemExit("Please provide --dataset_dir or --datasets")

    dataset_dirs = [Path(p) for p in (args.datasets if args.datasets else [args.dataset_dir])]
    result_dir = Path(args.result_dir) if args.result_dir else None

    # batch verify returns non-zero if any dataset fails
    any_failed = False

    for dataset_dir in dataset_dirs:
        if args.verify:
            # Verification mode
            # If args.verify looks like a plain filename, treat it as relative to dataset_dir
            vp = Path(args.verify)
            if vp.is_absolute() or vp.exists():
                checksum_path = vp
            else:
                checksum_path = dataset_dir / args.verify
            ok = verify_checksums(dataset_dir, checksum_path)
            if not ok:
                any_failed = True
            if result_dir:
                export_verify_csv(dataset_dir, checksum_path, result_dir=result_dir)
        else:
            # Generation mode
            output_path = Path(args.output) if args.output else (dataset_dir / "checksums.json")
            generate_checksums(
                dataset_dir,
                output_path=output_path,
                include_images=not args.no_images,
            )
            if result_dir:
                export_checksums_csv(
                    dataset_dir=dataset_dir,
                    checksums_json=output_path,
                    result_dir=result_dir,
                    include_images=not args.no_images,
                )

    if args.verify:
        raise SystemExit(1 if any_failed else 0)


if __name__ == "__main__":
    main()

