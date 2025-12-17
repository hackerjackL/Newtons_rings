from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from PIL import Image


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_png_uint(img: np.ndarray, path: Path) -> None:
    ensure_dir(path.parent)
    if img.dtype == np.uint16:
        Image.fromarray(img, mode="I;16").save(path)
    else:
        Image.fromarray(img).save(path)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def dump_yaml(path: Path, obj: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


