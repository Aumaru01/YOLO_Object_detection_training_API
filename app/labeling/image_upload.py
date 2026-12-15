"""Add images to a labeled (flat) folder, or create a new labeled folder."""

from __future__ import annotations

import io
import os
import re
import uuid

from pathlib import Path
from typing import Any

from app.config import IMAGE_EXTENSIONS
from app.datasets.build_info import record_run
from app.datasets.dataset_model import Dataset
from app.datasets.dataset_root import get_root, rel_id
from app.datasets.errors import DatasetError
from app.datasets.label_index import invalidate_cache
from app.datasets.paths import validate_group, validate_name
from app.datasets.yolo_format import write_class_names

_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+|\s+')


def _safe_file_name(filename: str) -> tuple[str, str]:
    name = Path((filename or "").replace("\\", "/")).name
    stem, suffix = os.path.splitext(name)
    suffix = suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        raise DatasetError(f"'{name}' is not a supported image ({', '.join(sorted(IMAGE_EXTENSIONS))}).")
    stem = _UNSAFE.sub("_", stem).strip("._") or "image"
    return stem[:150], suffix


def save_upload(ds: Dataset, filename: str, data: bytes) -> dict[str, Any]:
    """Store one uploaded image in the folder's images/ (unlabeled until saved in the editor)."""
    from PIL import Image

    if ds.kind != "flat":
        raise DatasetError("Upload into a labeled folder (images/ + labels/) — prepared datasets are built from those.")
    stem, suffix = _safe_file_name(filename)
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Exception:
        raise DatasetError(f"'{filename}' is not a readable image.")
    images_dir = ds.path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    target, i = images_dir / f"{stem}{suffix}", 2
    while target.exists():
        target, i = images_dir / f"{stem}_{i}{suffix}", i + 1
    tmp = images_dir / f".upload_{uuid.uuid4().hex}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, target)
    invalidate_cache(ds.path)
    return {"folder": "images", "path": target.name}


def create_folder(name: str, group: str, class_names: list[str]) -> dict[str, Any]:
    """A new, empty labeled folder: images/ + labels/ + classes.txt / notes.json."""
    name = validate_name(name, "folder name")
    group = validate_group(group)
    names = [n.strip() for n in class_names if n and n.strip()]
    if not names:
        raise DatasetError("Give at least one class name.")
    if len(set(names)) != len(names):
        raise DatasetError("Class names must be unique.")
    root = get_root()
    dest = root / group / name if group else root / name
    if dest.exists():
        raise DatasetError(f"'{dest.relative_to(root).as_posix()}' already exists.", 409)
    (dest / "images").mkdir(parents=True)
    (dest / "labels").mkdir()
    write_class_names(dest, names)
    invalidate_cache()
    record_run(dest, "labeled", {"action": "created in the Label tab", "classes": names})
    return {"id": rel_id(dest)}
