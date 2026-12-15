"""Append a class to a dataset folder's class list (existing indices stay valid)."""

from __future__ import annotations

import json

from pathlib import Path

from app.datasets.errors import DatasetError
from app.datasets.yaml_files import read_yaml, write_yaml
from app.datasets.yolo_format import write_class_names


def add_class(folder: Path, names: list[str], new_name: str) -> list[str]:
    """Add ``new_name`` as the last class in every class-name file of ``folder``
    (data.yaml, classes.txt, notes.json). Returns the new class list."""
    new_name = (new_name or "").strip()
    if not new_name:
        raise DatasetError("Class name cannot be empty.")
    if new_name in names:
        raise DatasetError(f"Class '{new_name}' already exists.")
    new_names = [*names, new_name]
    touched = False

    yaml_path = folder / "data.yaml"
    if yaml_path.is_file():
        config = read_yaml(yaml_path)
        if isinstance(config.get("names"), dict):
            config["names"][len(names)] = new_name
        else:
            config["names"] = new_names
        if "nc" in config:
            config["nc"] = len(new_names)
        write_yaml(yaml_path, config)
        touched = True
    if (folder / "classes.txt").is_file():
        (folder / "classes.txt").write_text("\n".join(new_names) + "\n", encoding="utf-8")
        touched = True
    notes = folder / "notes.json"
    if notes.is_file():
        data = json.loads(notes.read_text(encoding="utf-8"))
        cats = data.get("categories") or []
        if all(isinstance(c, str) for c in cats):
            cats.append(new_name)
        else:
            cats.append({"id": max((c.get("id", 0) for c in cats), default=-1) + 1, "name": new_name})
        data["categories"] = cats
        notes.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        touched = True
    if not touched:  # a folder with no class file yet
        write_class_names(folder, new_names)
    return new_names
