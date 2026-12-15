"""Validate an already-built (split) dataset and summarize its contents.
"""


from __future__ import annotations

import logging

from pathlib import Path
from typing import Any

import yaml

from app.config import IMAGE_EXTENSIONS
from app.datasets.paths import reject_windows_path
from app.datasets.yolo_format import img_to_label_path, locate_data_yaml, names_to_list

logger = logging.getLogger("backend_log")


def images_from_manifest(manifest: Path) -> list[Path]:
    """Read image paths (one per line) from a train.txt/val.txt-style manifest."""
    base = manifest.parent
    lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(Path(line) if Path(line).is_absolute() else base / line) for line in lines]


def check_split(split_source: Path) -> dict[str, Any]:
    """Count images in a split (dir or manifest .txt) and how many lack a label file."""
    if split_source.is_file():
        images = images_from_manifest(split_source)
        label_dir = f"<derived per-image from {split_source.name}>"
    else:
        if not split_source.exists():
            raise FileNotFoundError(f"Split not found: '{split_source}'.")
        images = [p for p in split_source.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        label_dir = str(split_source).replace("images", "labels", 1)

    missing_labels = [str(img) for img in images if not img_to_label_path(img).exists()]

    return {
        "image_dir": str(split_source),
        "label_dir": label_dir,
        "num_images": len(images),
        "num_missing_labels": len(missing_labels),
        "missing_labels_sample": missing_labels[:10],
    }


def validate_dataset(dataset_path: str | Path) -> dict[str, Any]:
    """Validate an already-built dataset (a data.yaml, found directly or
    recursively under dataset_path) and summarize its contents.
    """
    reject_windows_path(dataset_path, "dataset_path")
    dataset_path = Path(dataset_path)

    data_yaml = dataset_path if dataset_path.is_file() else locate_data_yaml(dataset_path)
    if data_yaml is None:
        raise FileNotFoundError(f"No data.yaml found under '{dataset_path}'.")

    with open(data_yaml, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if config.get("names") is None:
        raise ValueError(f"'{data_yaml}' is missing the required 'names' key.")
    names = names_to_list(config["names"])
    num_classes = len(names)

    root = Path(config.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = data_yaml.parent / root

    splits: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        rel = config.get(split)
        if rel is None:
            continue
        split_dir = Path(rel)
        if not split_dir.is_absolute():
            split_dir = root / split_dir
        splits[split] = check_split(split_dir)

    if "train" not in splits:
        raise ValueError(f"'{data_yaml}' does not define a 'train' split.")

    logger.info(
        "Preprocessed dataset '%s' — %d classes, splits=%s",
        data_yaml, num_classes, {k: v["num_images"] for k, v in splits.items()},
    )

    return {
        "data_yaml": str(data_yaml),
        "root": str(root),
        "num_classes": num_classes,
        "class_names": names,
        "splits": splits,
    }
