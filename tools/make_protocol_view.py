#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create protocol "views" of an existing dataset without duplicating images.

Motivation (benchmark-grade):
- Cross-Track evaluation needs train/val/test to use *different* observation tracks
  (e.g., train on RAW, test on sRGB) while keeping the *same ground truth*.
- We do NOT want to copy images; we only rewrite labels' `image` field to point
  to the chosen track within the same dataset directory.

Output structure:
  DATASET_DIR/
    views/
      <protocol_name>/
        labels/<split>.jsonl     # rewritten `image` per split
        manifest.json            # view manifest (splits/counts + track mapping)
        protocol.json            # full spec (source dataset + mapping)

Usage examples:
  python tools/make_protocol_view.py --dataset_dir out/vis512_v3_multidomain --preset raw2srgb
  python tools/make_protocol_view.py --dataset_dir out/vis512_v3_multidomain --preset srgb2raw
  python tools/make_protocol_view.py --dataset_dir out/vis512_v3_multidomain --name custom --map train=raw --map val=raw --map test_iid=srgb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, List, Tuple


def _iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _write_jsonl(path: Path, items: Iterable[Dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for obj in items:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n += 1
    return n


def _load_manifest_splits(dataset_dir: Path) -> Optional[Dict[str, int]]:
    p = dataset_dir / "manifest.json"
    if not p.exists():
        return None
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
        splits = m.get("splits", {}) or {}
        if isinstance(splits, dict) and splits:
            return {str(k): int(v) for k, v in splits.items()}
    except Exception:
        return None
    return None


def _resolve_out_dir(dataset_dir: Path, name: str, out_dir: Optional[Path]) -> Path:
    if out_dir is not None:
        return out_dir
    return dataset_dir / "views" / name


def _preset_mapping(preset: str) -> Dict[str, str]:
    """
    Return a split->track mapping template.
    We treat train/val as training-side splits; anything else as test-side.
    """
    p = str(preset).lower().strip()
    if p not in ("raw2srgb", "srgb2raw"):
        raise ValueError(f"Unknown preset: {preset}. Expected raw2srgb or srgb2raw.")
    train_track = "raw" if p == "raw2srgb" else "srgb"
    test_track = "srgb" if p == "raw2srgb" else "raw"
    return {
        "train": train_track,
        "val": train_track,
        # NOTE:
        # We intentionally do NOT enumerate all possible test_* taxonomy splits here.
        # For a paper-grade taxonomy tree, new splits will keep being added (e.g.,
        # test_ood_light_type/bandwidth/shape and their finer sub-splits).
        # The mapping logic in main() will treat any non-(train/val) split as test-side
        # when a preset is provided.
        "test": test_track,
        "test_iid": test_track,
    }


def _parse_kv_list(items: Optional[List[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not items:
        return out
    for s in items:
        if "=" not in s:
            raise ValueError(f"Bad value: {s} (expected key=value)")
        k, v = s.split("=", 1)
        out[str(k).strip()] = str(v).strip()
    return out


def _reservoir_sample_jsonl(path: Path, k: int, rng_seed: int) -> Tuple[List[Dict], List[int]]:
    """
    Deterministic reservoir sampling for a JSONL file.
    Returns sampled objects and their `index` values (if present).
    """
    import numpy as np

    k = int(max(0, k))
    if k <= 0:
        return [], []
    rng = np.random.default_rng(int(rng_seed))
    res: List[Dict] = []
    n = 0
    for obj in _iter_jsonl(path):
        if n < k:
            res.append(obj)
        else:
            j = int(rng.integers(0, n + 1))
            if j < k:
                res[j] = obj
        n += 1
    # Keep a stable order for writing (by label index if available)
    def _idx(o: Dict) -> int:
        try:
            return int(o.get("index", 0))
        except Exception:
            return 0
    res_sorted = sorted(res, key=_idx)
    idxs = [_idx(o) for o in res_sorted]
    return res_sorted, idxs


def _pick_image_rel(obj: Dict, track: str) -> str:
    tr = str(track).lower()
    if tr == "image":
        return str(obj.get("image", ""))
    imgs = obj.get("images", {}) or {}
    if isinstance(imgs, dict) and tr in imgs and imgs[tr]:
        return str(imgs[tr])
    # fallback to legacy `image`
    return str(obj.get("image", ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create protocol view labels (cross-track, etc.)")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Existing dataset directory")
    parser.add_argument("--name", type=str, default="raw2srgb", help="Protocol view name (folder name)")
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=["raw2srgb", "srgb2raw"],
        help="Convenience preset for split->track mapping",
    )
    parser.add_argument(
        "--map",
        type=str,
        action="append",
        default=None,
        help="Override mapping entry like split=raw|srgb|image (repeatable)",
    )
    parser.add_argument(
        "--limit",
        type=str,
        action="append",
        default=None,
        help="Optional few-shot limit like split=100 (repeatable). Applies after track mapping.",
    )
    parser.add_argument(
        "--limit_seed",
        type=int,
        default=12345,
        help="Seed for deterministic few-shot sampling (default: 12345).",
    )
    parser.add_argument(
        "--default_track",
        type=str,
        default="srgb",
        choices=["raw", "srgb", "image"],
        help="Default track for splits not explicitly mapped",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Optional output directory. Default: DATASET_DIR/views/<name>",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    labels_src = dataset_dir / "labels"
    if not labels_src.exists():
        raise FileNotFoundError(f"labels/ not found under: {dataset_dir}")

    mapping: Dict[str, str] = {}
    if args.preset:
        mapping.update(_preset_mapping(args.preset))
    if args.map:
        for s in args.map:
            if "=" not in s:
                raise ValueError(f"Bad --map value: {s} (expected split=track)")
            sp, tr = s.split("=", 1)
            mapping[str(sp).strip()] = str(tr).strip().lower()

    limits_raw = _parse_kv_list(args.limit)
    limits: Dict[str, int] = {}
    for k, v in limits_raw.items():
        try:
            limits[str(k)] = int(v)
        except Exception:
            raise ValueError(f"Bad --limit value: {k}={v} (expected integer)")

    out_dir = _resolve_out_dir(dataset_dir, name=str(args.name), out_dir=Path(args.out_dir) if args.out_dir else None)
    out_labels = out_dir / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Decide which splits to materialize
    manifest_splits = _load_manifest_splits(dataset_dir)
    if manifest_splits is not None:
        splits = list(manifest_splits.keys())
    else:
        # fallback: list *.jsonl in labels/
        splits = sorted([p.stem for p in labels_src.glob("*.jsonl")])

    counts: Dict[str, int] = {}
    selected_indices: Dict[str, List[int]] = {}
    for sp in splits:
        src_path = labels_src / f"{sp}.jsonl"
        if not src_path.exists():
            continue
        # Preset semantics: train/val use train-side track; any other split is test-side.
        # This makes presets future-proof for arbitrary taxonomy trees without needing
        # to list split names in code.
        if args.preset:
            p = str(args.preset).lower().strip()
            train_track = "raw" if p == "raw2srgb" else "srgb"
            test_track = "srgb" if p == "raw2srgb" else "raw"
            if sp in ("train", "val"):
                tr = train_track
            else:
                tr = test_track
        else:
            tr = mapping.get(sp, str(args.default_track).lower())

        # Apply optional few-shot sampling for this split
        k_limit = limits.get(sp, None)
        if k_limit is not None:
            sampled, idxs = _reservoir_sample_jsonl(
                src_path,
                k=int(k_limit),
                rng_seed=int(args.limit_seed) + 1009 * (abs(hash(sp)) % 1000000),
            )
            selected_indices[sp] = idxs
            src_iter: Iterable[Dict] = sampled
        else:
            # Stream for large splits (no full materialization).
            src_iter = _iter_jsonl(src_path)

        def _gen(items: Iterable[Dict]):
            for obj in items:
                obj2 = dict(obj)
                obj2["image"] = _pick_image_rel(obj, track=tr)
                obj2["view"] = {
                    "protocol": str(args.name),
                    "track": tr,
                    "source_dataset_dir": str(dataset_dir).replace("\\", "/"),
                }
                # Keep domains.track consistent with the view track for v3 reporting
                dom = obj2.get("domains", {}) or {}
                if isinstance(dom, dict):
                    dom2 = dict(dom)
                    dom2["track"] = str(tr)
                    obj2["domains"] = dom2
                yield obj2

        n = _write_jsonl(out_labels / f"{sp}.jsonl", _gen(src_iter))
        counts[sp] = int(n)

    view_manifest = {
        "view_name": str(args.name),
        "source_dataset_dir": str(dataset_dir).replace("\\", "/"),
        "splits": counts,
        "default_track": str(args.default_track).lower(),
        "split_track_map": {k: mapping.get(k, str(args.default_track).lower()) for k in counts.keys()},
        "limits": {k: int(v) for k, v in limits.items() if k in counts},
        "limit_seed": int(args.limit_seed),
        "selected_indices": {k: v for k, v in selected_indices.items() if k in counts},
    }
    (out_dir / "manifest.json").write_text(json.dumps(view_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    protocol = {
        "name": str(args.name),
        "source_dataset_dir": str(dataset_dir).replace("\\", "/"),
        "mapping_preset": str(args.preset) if args.preset else None,
        "default_track": str(args.default_track).lower(),
        "split_track_map": view_manifest["split_track_map"],
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] Wrote view labels to: {str(out_labels).replace('\\', '/')}")
    print("Next steps:")
    print(f"  python baselines/run_baseline.py --dataset_dir {dataset_dir} --labels_dir {out_labels} --track image --protocol {args.name}")
    print(f"  python benchmark/evaluate.py --dataset_dir {dataset_dir} --labels_dir {out_labels} --pred_dir <PRED_DIR>")


if __name__ == "__main__":
    main()

