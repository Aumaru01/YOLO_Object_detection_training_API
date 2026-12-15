"""Preprocess (split): build or incrementally update a trainable YOLO dataset
from one or more flat-export sources. See README.md for details.
"""


from __future__ import annotations

import logging
import random
import shutil

from pathlib import Path
from typing import Any

import yaml

from app.config import IMAGE_EXTENSIONS
from app.datasets.paths import reject_windows_path
from app.datasets.preprocess_state import load_processed_set, save_processed_set
from app.datasets.yolo_format import find_class_names, names_to_list
from app.training.dataset_validation import validate_dataset

logger = logging.getLogger("backend_log")


def _unique_destination(dst_dir: Path, filename: str) -> Path:
    """Return a non-colliding path for filename inside dst_dir, suffixing on collision."""
    dst = dst_dir / filename
    if not dst.exists():
        return dst

    stem, suffix = Path(filename).stem, Path(filename).suffix
    i = 1
    while (candidate := dst_dir / f"{stem}_{i}{suffix}").exists():
        i += 1
    return candidate


def _remap_label_file(src_label: Path, dst_label: Path, class_remap: dict[int, int]) -> None:
    """Copy a YOLO label file, rewriting class indices per class_remap."""
    lines_out = []
    for line in src_label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        old_cls = int(parts[0])
        if old_cls not in class_remap:
            raise ValueError(
                f"Label '{src_label}' references class index {old_cls}, which has "
                "no matching entry in the incoming class list."
            )
        parts[0] = str(class_remap[old_cls])
        lines_out.append(" ".join(parts))
    dst_label.write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")


def _looks_like_flat_source(source_dir: Path) -> bool:
    """A flat export: an images/ folder plus a labels/ or label/ folder."""
    if not (source_dir / "images").exists():
        return False
    return (source_dir / "labels").exists() or (source_dir / "label").exists()


def _discover_sources(raw_path: Path, output_path: Path) -> list[Path]:
    """Find flat-export sources under raw_path: raw_path itself if it is one,
    else its immediate subdirectories that are. Excludes anything under
    output_path, so a previous run's output is never re-ingested as raw input.
    """
    if not raw_path.exists():
        raise FileNotFoundError(f"raw_path '{raw_path}' does not exist.")

    candidates = (
        [raw_path] if _looks_like_flat_source(raw_path)
        else sorted(d for d in raw_path.iterdir() if d.is_dir() and _looks_like_flat_source(d))
    )
    output_resolved = output_path.resolve()
    return [d for d in candidates if not d.resolve().is_relative_to(output_resolved)]


def preprocess_data(
    raw_path: str | Path | list[str | Path],
    output_path: str | Path,
    val_ratio: float = 0.1,
    test_ratio: float = 0.0,
) -> dict[str, Any]:
    """Build (or incrementally update) a YOLO dataset at output_path from one or
    more flat-export sources at raw_path.

    raw_path is either a single flat source (images/ + labels/ or label/ +
    class names) or a folder of several such sources as immediate
    subdirectories (e.g. label1/, label2/, ...). Each source's class names
    are merged into one list and its label indices remapped to match.
    Re-running with the same raw_path/output_path only processes images not
    already incorporated (tracked in a state file under output_path), split
    independently per source — so adding a new source, or new images to an
    existing one, extends the existing train/val/test split rather than
    reshuffling it. Nothing under raw_path is ever modified: images are
    symlinked into output_path where possible (not copied), falling back to
    real copies if the output filesystem doesn't support symlinks (e.g. many
    CIFS/SMB mounts) — only their remapped labels are otherwise written
    there. raw_path may also be a list of such paths, whose sources are
    all merged into the one output. See README.md for details.
    """
    if val_ratio + test_ratio >= 1:
        raise ValueError(
            f"val_ratio ({val_ratio}) + test_ratio ({test_ratio}) must leave room "
            "for a non-empty train split (sum must be < 1)."
        )
    raw_paths = [Path(p) for p in (raw_path if isinstance(raw_path, (list, tuple)) else [raw_path])]
    if not raw_paths:
        raise ValueError("At least one raw_path is required.")
    for p in raw_paths:
        reject_windows_path(p, "raw_path")
    reject_windows_path(output_path, "output_path")

    raw_path = raw_paths[0] if len(raw_paths) == 1 else ", ".join(str(p) for p in raw_paths)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    sources: list[Path] = []
    for p in raw_paths:
        for src in _discover_sources(p, output_path):
            if src not in sources:
                sources.append(src)
    if not sources:
        raise FileNotFoundError(
            f"No YOLO-format source found under '{raw_path}' (expected images/ + "
            "labels/ or label/, directly there or in immediate subdirectories)."
        )

    existing_yaml = output_path / "data.yaml"
    if existing_yaml.exists():
        with open(existing_yaml, "r", encoding="utf-8") as f:
            names = names_to_list((yaml.safe_load(f) or {}).get("names", []))
    else:
        names = []

    processed = load_processed_set(output_path)
    added = {"train": 0, "val": 0, "test": 0}
    new_classes: list[str] = []
    skipped_no_label: list[str] = []
    sources_touched: list[str] = []
    symlinks_supported = True

    for source in sources:
        labels_dir = source / "labels" if (source / "labels").exists() else source / "label"
        images_dir = source / "images"

        source_names = find_class_names(source)
        if source_names is None:
            raise FileNotFoundError(
                f"No class names found for source '{source}' — expected a data.yaml "
                "with 'names', a classes.txt, or a notes.json."
            )

        original_num_classes = len(names)
        class_remap: dict[int, int] = {}
        for idx, name in enumerate(source_names):
            if name in names:
                class_remap[idx] = names.index(name)
            else:
                names.append(name)
                class_remap[idx] = len(names) - 1
        new_classes.extend(names[original_num_classes:])

        all_images = [p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        new_images = [p for p in all_images if str(p.resolve()) not in processed]
        if not new_images:
            continue

        random.shuffle(new_images)
        n_val = round(len(new_images) * val_ratio)
        n_test = round(len(new_images) * test_ratio)
        split_assignment = (
            [("val", p) for p in new_images[:n_val]]
            + [("test", p) for p in new_images[n_val:n_val + n_test]]
            + [("train", p) for p in new_images[n_val + n_test:]]
        )

        for split, img in split_assignment:
            label_src = labels_dir / img.relative_to(images_dir).with_suffix(".txt")
            if not label_src.exists():
                skipped_no_label.append(str(img))
                continue

            dst_images_dir = output_path / split / "images"
            dst_labels_dir = output_path / split / "labels"
            dst_images_dir.mkdir(parents=True, exist_ok=True)
            dst_labels_dir.mkdir(parents=True, exist_ok=True)

            dst_image = _unique_destination(dst_images_dir, img.name)
            src_image = img.resolve()
            if symlinks_supported:
                try:
                    dst_image.symlink_to(src_image)
                except OSError:
                    symlinks_supported = False
                    logger.warning(
                        "'%s' doesn't support symlinks (%s) — falling back to copying "
                        "images instead (uses more disk).",
                        output_path, src_image,
                    )
                    if dst_image.is_symlink() or dst_image.exists():
                        dst_image.unlink()
                    shutil.copy2(src_image, dst_image)
            else:
                shutil.copy2(src_image, dst_image)
            _remap_label_file(label_src, dst_labels_dir / dst_image.with_suffix(".txt").name, class_remap)

            processed.add(str(img.resolve()))
            added[split] += 1
            if source.name not in sources_touched:
                sources_touched.append(source.name)

    config: dict[str, Any] = {"path": str(output_path), "names": names, "nc": len(names)}
    for split in ("train", "val", "test"):
        if (output_path / split / "images").exists():
            config[split] = f"{split}/images"

    if "train" not in config:
        raise FileNotFoundError(f"No usable images found across sources under '{raw_path}'.")

    with open(output_path / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)

    save_processed_set(output_path, processed)

    logger.info(
        "Preprocessed '%s' -> '%s' — sources=%s, +train=%d +val=%d +test=%d, "
        "%d new classes, %d skipped (no label).",
        raw_path, output_path, sources_touched, added["train"], added["val"], added["test"],
        len(new_classes), len(skipped_no_label),
    )

    summary = validate_dataset(output_path)
    summary["added"] = {
        "sources": sources_touched,
        "train": added["train"],
        "val": added["val"],
        "test": added["test"],
        "new_classes": new_classes,
        "skipped_no_label": skipped_no_label,
    }
    return summary
