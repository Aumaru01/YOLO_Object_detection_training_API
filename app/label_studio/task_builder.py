"""Build Label Studio tasks (with pre-filled boxes) from a YOLO dataset.
"""


from __future__ import annotations

import logging
import os

from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urlencode

from app.datasets.dataset_model import Dataset, Folder
from app.datasets.dataset_root import get_root
from app.datasets.errors import DatasetError
from app.datasets.image_files import image_size
from app.datasets.label_index import list_images

logger = logging.getLogger("label_studio")


def _image_ref(
    ds: Dataset, folder: Folder, rel: str, mode: str,
    api_base_url: str, document_root: Optional[str],
) -> str:
    if mode == "url":
        q = urlencode({"ds": ds.id, "folder": folder.key, "path": rel, "root": str(get_root())})
        return f"{api_base_url.rstrip('/')}/datasets/file?{q}"
    if mode == "local_files":
        if not document_root:
            raise DatasetError("document_root is required for local_files mode.")
        img = Path(os.path.abspath(folder.images_dir / rel))
        root = Path(os.path.abspath(document_root))
        if not img.is_relative_to(root):
            # Symlinked images (preprocessed datasets) may live elsewhere — try their target.
            img = img.resolve()
            if not img.is_relative_to(root.resolve()):
                raise DatasetError(
                    f"Image '{img}' is not under document_root '{document_root}'. Set document_root "
                    "to a folder containing the dataset (Label Studio's LOCAL_FILES_DOCUMENT_ROOT)."
                )
            root = root.resolve()
        return "/data/local-files/?d=" + quote(img.relative_to(root).as_posix())
    raise DatasetError("mode must be 'url' or 'local_files'.")


def build_tasks(
    ds: Dataset,
    folders: Optional[list[str]] = None,
    mode: str = "url",
    api_base_url: str = "",
    document_root: Optional[str] = None,
    as_predictions: bool = False,
    include_unlabeled: bool = True,
) -> list[dict[str, Any]]:
    keys = folders or [f.key for f in ds.folders if "/" not in f.key]
    names = ds.class_names
    tasks: list[dict[str, Any]] = []
    for key in keys:
        folder = ds.folder(key)
        page = list_images(ds, key, 0, 10 ** 9)
        for item in page["items"]:
            rel = item["path"]
            if not item["has_label"] and not include_unlabeled:
                continue
            img = folder.images_dir / rel
            try:
                width, height = image_size(img)
            except Exception as exc:
                logger.warning("Skipping unreadable image %s: %s", img, exc)
                continue
            results = []
            for i, b in enumerate(item["boxes"]):
                cls = b["cls"]
                label = names[cls] if 0 <= cls < len(names) else f"class_{cls}"
                results.append({
                    "id": f"r{i}",
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "original_width": width,
                    "original_height": height,
                    "image_rotation": 0,
                    "value": {
                        "x": max(0.0, (b["x"] - b["w"] / 2) * 100),
                        "y": max(0.0, (b["y"] - b["h"] / 2) * 100),
                        "width": b["w"] * 100,
                        "height": b["h"] * 100,
                        "rotation": 0,
                        "rectanglelabels": [label],
                    },
                })
            task: dict[str, Any] = {
                "data": {
                    "image": _image_ref(ds, folder, rel, mode, api_base_url, document_root),
                    "dataset": ds.id,
                    "split": key,
                    "file": rel,
                },
            }
            if item["has_label"]:
                block = {"result": results}
                if as_predictions:
                    task["predictions"] = [{"model_version": f"yolo:{ds.id}", "result": results}]
                else:
                    task["annotations"] = [block]
            tasks.append(task)
    return tasks
