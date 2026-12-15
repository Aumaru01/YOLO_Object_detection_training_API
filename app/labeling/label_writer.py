"""Write YOLO label files (class x_center y_center width height, normalized)."""

from __future__ import annotations

import os

from pathlib import Path
from typing import Any, Iterable


def clean_boxes(boxes: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clip boxes to the image (0..1) and drop empty ones."""
    out = []
    for b in boxes:
        x1 = min(max(b["x"] - b["w"] / 2, 0.0), 1.0)
        x2 = min(max(b["x"] + b["w"] / 2, 0.0), 1.0)
        y1 = min(max(b["y"] - b["h"] / 2, 0.0), 1.0)
        y2 = min(max(b["y"] + b["h"] / 2, 0.0), 1.0)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        out.append({"cls": int(b["cls"]), "x": (x1 + x2) / 2, "y": (y1 + y2) / 2, "w": x2 - x1, "h": y2 - y1})
    return out


def label_text(boxes: Iterable[dict[str, Any]]) -> str:
    lines = [f"{b['cls']} {b['x']:.6f} {b['y']:.6f} {b['w']:.6f} {b['h']:.6f}" for b in boxes]
    return "\n".join(lines) + ("\n" if lines else "")


def write_label_file(path: Path, boxes: Iterable[dict[str, Any]]) -> None:
    """Atomically (re)write a label file; an empty list writes an empty file (background image)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(label_text(boxes), encoding="utf-8")
    os.replace(tmp, path)
