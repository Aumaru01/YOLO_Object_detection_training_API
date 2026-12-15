"""The .pt to export and the exports that already sit next to it.
"""


from __future__ import annotations

import time

from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.config import PROJECT_DIR


def resolve_pt_path(path: str) -> Path:
    path = (path or "").strip()
    if not path:
        raise HTTPException(400, "Enter the path of a .pt weights file.")
    if "\\" in path:
        raise HTTPException(400, "Windows-style paths aren't supported — use the Linux path on this server.")
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = PROJECT_DIR / p
    if not p.is_file():
        raise HTTPException(404, f"'{path}' not found on the server.")
    if p.suffix.lower() != ".pt":
        raise HTTPException(400, f"'{p.name}' is not a .pt file — only PyTorch weights can be exported.")
    return p


def file_entry(p: Path, source_mtime: float) -> dict[str, Any]:
    if p.is_dir():
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    else:
        size = p.stat().st_size
    mtime = p.stat().st_mtime
    return {
        "path": str(p),
        "name": p.name,
        "is_dir": p.is_dir(),
        "size": size,
        "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime)),
        "stale": mtime < source_mtime,  # older than the .pt it came from
    }


def existing_exports(pt: Path) -> dict[str, Any]:
    src_m = pt.stat().st_mtime
    onnx = pt.with_suffix(".onnx")
    ov = pt.parent / f"{pt.stem}_openvino_model"
    return {
        "onnx": file_entry(onnx, src_m) if onnx.is_file() else None,
        "openvino": file_entry(ov, src_m) if ov.is_dir() else None,
    }
