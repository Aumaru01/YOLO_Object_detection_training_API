"""Resolve a user-entered model weights path.
"""


from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException

from app.config import PROJECT_DIR

MODEL_SUFFIXES = {".pt", ".onnx", ".engine", ".torchscript"}


def resolve_weights_path(path: str) -> Path:
    path = (path or "").strip()
    if not path:
        raise HTTPException(400, "Enter the path of a model weights file.")
    if "\\" in path:
        raise HTTPException(400, "Windows-style paths aren't supported — use the Linux path on this server.")
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = PROJECT_DIR / p
    if not p.exists():
        raise HTTPException(404, f"'{path}' not found on the server.")
    if p.is_file() and p.suffix.lower() not in MODEL_SUFFIXES:
        raise HTTPException(400, f"Unsupported model file '{p.name}' — expected {', '.join(sorted(MODEL_SUFFIXES))}.")
    return p
