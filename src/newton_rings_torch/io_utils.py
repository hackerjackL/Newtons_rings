"""
I/O Utilities for Newton's Rings Dataset Generation

Provides functions for:
- Directory management
- Image saving (PNG, 8/16-bit)
- JSONL label file handling
- YAML configuration I/O

Author: Anonymous
License: MIT
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from PIL import Image


def ensure_dir(p: Path) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        p: Path to directory
    
    Returns:
        The same path (for chaining)
    """
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_png_uint(img: np.ndarray, path: Path) -> None:
    """
    Save an unsigned integer image as PNG.
    
    Supports both uint8 (8-bit) and uint16 (16-bit) images.
    
    Args:
        img: Image array (uint8 or uint16)
        path: Output file path
    """
    ensure_dir(path.parent)
    # Grayscale 16-bit
    if img.ndim == 2 and img.dtype == np.uint16:
        Image.fromarray(img, mode="I;16").save(path)
        return

    # RGB is saved as uint8 PNG for broad compatibility.
    if img.ndim == 3 and img.shape[2] == 3:
        if img.dtype == np.uint16:
            # Save as 16-bit RGB
            # Mode "I;16" is for single channel. For RGB 16-bit, PIL uses "I" mode but it's tricky.
            # Actually, PIL supports 'I;16' for single channel. For RGB 16-bit, it's better to use OpenCV or specific PIL mode.
            # PIL 'RGB' mode implies 8-bit per channel.
            # To save 16-bit RGB, we can use OpenCV which handles it natively and correctly.
            import cv2
            # OpenCV uses BGR
            cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            return
        
        if img.dtype != np.uint8:
            img8 = np.clip(img.astype(np.float64), 0, 255).astype(np.uint8)
        else:
            img8 = img
        Image.fromarray(img8, mode="RGB").save(path)
        return

    # Default: 8-bit grayscale
    Image.fromarray(img).save(path)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    """
    Append a JSON object to a JSONL file.
    
    Each object is written as a single line.
    
    Args:
        path: Path to JSONL file
        obj: Dictionary to serialize and append
    """
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def dump_yaml(path: Path, obj: Dict[str, Any]) -> None:
    """
    Write a dictionary to a YAML file.
    
    Args:
        path: Output file path
        obj: Dictionary to serialize
    """
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)
