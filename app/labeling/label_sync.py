"""
Save an image's boxes (and delete images) in the opened folder AND in its
downstream copies, so the next training run uses the fix. Class ids are
remapped by class name; a name a copy's dataset lacks is appended to it.
"""

from __future__ import annotations

import json
import logging
import os
import threading

from pathlib import Path
from typing import Any

from app.datasets.dataset_model import Dataset
from app.datasets.image_files import image_path
from app.datasets.label_index import invalidate_cache
from app.labeling.class_add import add_class
from app.labeling.label_copies import LabelCopy, find_copies
from app.labeling.label_writer import clean_boxes, write_label_file

logger = logging.getLogger("labeling")
_lock = threading.Lock()  # one label write / delete at a time (state files are shared)


def copies_of(ds: Dataset, folder_key: str, rel: str) -> list[LabelCopy]:
    img = image_path(ds, folder_key, rel)
    own = os.path.abspath(img)
    # A symlinked split image resolves to its source, whose copies include itself.
    return [c for c in find_copies(img) if os.path.abspath(c.image) != own]


def save_labels(ds: Dataset, folder_key: str, rel: str, boxes: list[dict[str, Any]]) -> dict[str, Any]:
    img = image_path(ds, folder_key, rel)
    label = ds.folder(folder_key).label_for(img)
    boxes = clean_boxes(boxes)
    names = ds.class_names
    unknown = sum(1 for b in boxes if not 0 <= b["cls"] < len(names))
    synced = []
    with _lock:
        write_label_file(label, boxes)
        for copy in copies_of(ds, folder_key, rel):
            copy_names = list(copy.dataset.class_names)
            added, mapped = [], []
            for b in boxes:
                if not 0 <= b["cls"] < len(names):
                    continue  # unknown class id: no name to map by
                name = names[b["cls"]]
                if name not in copy_names:
                    copy_names = add_class(copy.dataset.path, copy_names, name)
                    added.append(name)
                mapped.append({**b, "cls": copy_names.index(name)})
            write_label_file(copy.label, mapped)
            invalidate_cache(copy.dataset.path)
            synced.append({**copy.describe(), "added_classes": added})
    invalidate_cache(ds.path)
    logger.info("Saved %d box(es) for %s/%s/%s (+%d downstream copies)", len(boxes), ds.id, folder_key, rel, len(synced))
    return {"path": rel, "boxes": boxes, "synced": synced, "unknown_class_boxes_not_synced": unknown}


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _forget(copy: LabelCopy) -> None:
    """Drop the copy's record from its state file, so the state matches the folder."""
    sf = copy.state_file
    data = json.loads(sf.read_text(encoding="utf-8"))
    if "merged" in data:
        data["merged"].pop(copy.state_key, None)
        text = json.dumps(data, indent=1)
    else:
        data["processed_images"] = sorted(e for e in data.get("processed_images", []) if e != copy.state_key)
        text = json.dumps(data, indent=2)
    tmp = sf.with_name(f"{sf.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, sf)


def delete_image(ds: Dataset, folder_key: str, rel: str) -> dict[str, Any]:
    """Delete an image + its label here and in every downstream copy."""
    img = image_path(ds, folder_key, rel)
    label = ds.folder(folder_key).label_for(img)
    with _lock:
        copies = copies_of(ds, folder_key, rel)
        for copy in reversed(copies):  # furthest downstream first
            _unlink(copy.image)
            _unlink(copy.label)
            _forget(copy)
            invalidate_cache(copy.dataset.path)
        _unlink(img)
        _unlink(label)
    invalidate_cache(ds.path)
    logger.info("Deleted %s/%s/%s (+%d downstream copies)", ds.id, folder_key, rel, len(copies))
    return {"deleted": rel, "copies_deleted": [c.describe() for c in copies]}
