from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _run_classical(data_root: Path, split: str, algo: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if algo in ("template", "all"):
        try:
            from baselines.methods.classical.template_matching import run_baseline as run_template
        except ModuleNotFoundError as e:
            print(f"[Skip] template_matching unavailable: {e}")
        else:
            run_template(str(data_root), split=split, save_dir=str(out_dir / "template_matching"))
    if algo in ("hough", "all"):
        try:
            from baselines.methods.classical.hough_transform import run_baseline as run_hough
        except ModuleNotFoundError as e:
            print(f"[Skip] hough_transform unavailable: {e}")
        else:
            run_hough(str(data_root), split=split, save_dir=str(out_dir / "hough_transform"))
    if algo in ("phase", "all"):
        try:
            from baselines.methods.classical.phase_unwrapping import run_baseline as run_phase
        except ModuleNotFoundError as e:
            print(f"[Skip] phase_unwrapping unavailable: {e}")
        else:
            run_phase(str(data_root), split=split, save_dir=str(out_dir / "phase_unwrapping"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Baseline Runner")
    parser.add_argument("--method", required=True, choices=["classical", "ml", "dl"])
    parser.add_argument("--data_root", required=True, help="Dataset root directory (e.g., out/benchmark_easy)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--algo", default="all", choices=["all", "template", "hough", "phase"])
    parser.add_argument("--output_dir", default="results", help="Directory to save results")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"data_root not found: {data_root}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / args.method / data_root.name / f"{args.split}_{ts}"

    if args.method == "classical":
        _run_classical(data_root=data_root, split=args.split, algo=args.algo, out_dir=out_dir)
        return

    raise NotImplementedError(f"Method not wired yet: {args.method}")


if __name__ == "__main__":
    main()
