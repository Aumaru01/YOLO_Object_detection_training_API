"""Find model weight files under a folder (recursive), with a project name for each.
"""


from __future__ import annotations

import os
import time

from pathlib import Path
from typing import Any

from app.inference.weights_path import MODEL_SUFFIXES

MAX_DIRS = 20000         # stop walking huge trees (e.g. a dataset root by mistake)
MAX_FILES = 5000
SKIP_DIRS = {"__pycache__", "node_modules", "venv", ".venv", "images", "labels"}
# ultralytics run sub-folders: the project is the folder above these
RUN_DIR_NAMES = {"weights", "val", "test"}


def resolve_folder(path: str) -> Path:
    from app.config import PROJECT_DIR
    path = (path or "").strip()
    if not path:
        raise ValueError("Enter the folder to scan.")
    if "\\" in path:
        raise ValueError("Windows-style paths aren't supported — use the Linux path on this server.")
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = PROJECT_DIR / p
    if not p.exists():
        raise FileNotFoundError(f"'{path}' not found on the server.")
    if not p.is_dir():
        raise ValueError(f"'{path}' is not a folder.")
    return p


def _project_of(rel: Path, root: Path) -> str:
    """models/<job>/train/weights/best.pt -> <job>; <job>/<job>.pt -> <job>."""
    parts = list(rel.parent.parts)
    while parts and (parts[-1] in RUN_DIR_NAMES or parts[-1].startswith("train")):
        parts.pop()
    return "/".join(parts) if parts else root.name


def _role(path: Path, project: str) -> str:
    stem = path.stem
    if stem == project.rsplit("/", 1)[-1]:
        return "project"
    if stem in ("best", "last"):
        return stem
    return "other"


def scan(root: Path) -> dict[str, Any]:
    """Every model file under root, newest first."""
    models: list[dict[str, Any]] = []
    dirs = 0
    truncated = False
    for current, subdirs, files in os.walk(root, followlinks=False):
        dirs += 1
        if dirs > MAX_DIRS or len(models) >= MAX_FILES:
            truncated = True
            break
        subdirs[:] = sorted(d for d in subdirs if not d.startswith(".") and d not in SKIP_DIRS)
        for name in files:
            p = Path(current, name)
            if p.suffix.lower() not in MODEL_SUFFIXES:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            rel = p.relative_to(root)
            project = _project_of(rel, root)
            models.append({
                "path": str(p),
                "rel": rel.as_posix(),
                "name": name,
                "format": p.suffix.lower().lstrip("."),
                "project": project,
                "role": _role(p, project),
                "size": st.st_size,
                "mtime": st.st_mtime,
                "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            })
    models.sort(key=lambda m: m["mtime"], reverse=True)
    return {"root": str(root), "models": models, "dirs_scanned": dirs, "truncated": truncated}
