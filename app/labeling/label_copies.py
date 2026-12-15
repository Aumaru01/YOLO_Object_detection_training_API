"""
Find the copies of an image that the pipeline made downstream, so a label
edit (or a delete) can be applied to them too:

  1.labeled/x/images/a.jpg --re-index--> 2.reindex/images/a.jpg --split--> 3.preprocess/train/images/a.jpg

Re-index records ``source -> copied file name`` in .reindex_state.json; split
records the source path in .preprocess_state.json and writes the image as
``<name>`` (or ``<stem>_<n><ext>`` on a name clash) into one split folder — a
symlink, or a real copy on filesystems without symlinks (e.g. CIFS), which is
matched by file name + size.
"""

from __future__ import annotations

import json
import threading

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from app.config import SPLIT_NAMES
from app.datasets.dataset_discovery import discover
from app.datasets.dataset_model import Dataset
from app.datasets.preprocess_state import PREPROCESS_STATE_FILE
from app.datasets.reindex_merge import REINDEX_STATE_FILE

MAX_NAME_SUFFIX = 30  # split names clashes <stem>_1 ... <stem>_N


@dataclass
class LabelCopy:
    dataset: Dataset
    kind: str            # "reindexed" | "prepared"
    image: Path
    label: Path
    state_file: Path
    state_key: str       # source path the copy is recorded under in state_file

    def describe(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset.id,
            "kind": self.kind,
            "image": self.image.relative_to(self.dataset.path).as_posix(),
            "label": self.label.relative_to(self.dataset.path).as_posix(),
        }


# Parsed state files, keyed by path and re-read when the file changes.
_cache: dict[str, tuple[tuple[int, int], Any]] = {}
_cache_lock = threading.Lock()


def _load_state(path: Path, derive: Callable[[dict], Any]) -> Any:
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    with _cache_lock:
        hit = _cache.get(str(path))
        if hit and hit[0] == stamp:
            return hit[1]
    value = derive(json.loads(path.read_text(encoding="utf-8")))
    with _cache_lock:
        _cache[str(path)] = (stamp, value)
    return value


def _reindex_map(path: Path) -> dict[str, str]:
    return _load_state(path, lambda d: dict(d.get("merged", {})))


def _processed_set(path: Path) -> set[str]:
    return _load_state(path, lambda d: set(d.get("processed_images", [])))


def pipeline_datasets() -> list[Dataset]:
    """Datasets built by re-index or split (the only places copies can live)."""
    return [d for d in discover()
            if (d.path / REINDEX_STATE_FILE).is_file() or (d.path / PREPROCESS_STATE_FILE).is_file()]


def _prepared_copy(ds: Dataset, source: Path, size: int) -> Optional[tuple[Path, Path]]:
    names = [source.name] + [f"{source.stem}_{i}{source.suffix}" for i in range(1, MAX_NAME_SUFFIX + 1)]
    for folder in ds.folders:
        if folder.key not in SPLIT_NAMES:
            continue
        for name in names:
            candidate = folder.images_dir / name
            try:
                if candidate.is_symlink():
                    same = candidate.resolve() == source
                else:
                    same = candidate.stat().st_size == size
            except OSError:
                continue
            if same:
                return candidate, folder.label_for(candidate)
    return None


def find_copies(image: Path, datasets: Optional[list[Dataset]] = None,
                _seen: Optional[set[str]] = None) -> list[LabelCopy]:
    """Every downstream copy of ``image`` (copies of copies included), nearest first."""
    datasets = pipeline_datasets() if datasets is None else datasets
    seen = _seen if _seen is not None else set()
    source = image.resolve()
    key = str(source)
    if key in seen:
        return []
    seen.add(key)
    try:
        size = source.stat().st_size
    except OSError:
        return []

    copies: list[LabelCopy] = []
    for ds in datasets:
        reindex_state = ds.path / REINDEX_STATE_FILE
        if reindex_state.is_file():
            target = _reindex_map(reindex_state).get(key)
            if target and not target.startswith("("):  # "(matched existing file)" has no known copy
                img = ds.path / "images" / target
                if img.is_file():
                    label = ds.path / "labels" / f"{Path(target).stem}.txt"
                    copies.append(LabelCopy(ds, "reindexed", img, label, reindex_state, key))
                    copies += find_copies(img, datasets, seen)
        split_state = ds.path / PREPROCESS_STATE_FILE
        if split_state.is_file() and key in _processed_set(split_state):
            hit = _prepared_copy(ds, source, size)
            if hit:
                copies.append(LabelCopy(ds, "prepared", hit[0], hit[1], split_state, key))
    return copies
