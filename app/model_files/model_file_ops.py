"""Checkpoint info, rename and delete for one model file.
"""


from __future__ import annotations

import logging
import re
import threading

from pathlib import Path
from typing import Any

from app.inference import loaded_model
from app.inference.checkpoint_info import checkpoint_epoch_info
from app.inference.weights_path import MODEL_SUFFIXES

logger = logging.getLogger("api_log")

_info_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
_info_lock = threading.Lock()
NAME_RE = re.compile(r"^[\w.\-]+$")


def model_file(path: str) -> Path:
    """An existing model weights file (absolute path)."""
    p = Path((path or "").strip())
    if not p.is_absolute():
        raise ValueError("Give the absolute path of the model file.")
    if p.suffix.lower() not in MODEL_SUFFIXES:
        raise ValueError(f"'{p.name}' is not a model file ({', '.join(sorted(MODEL_SUFFIXES))}).")
    if not p.is_file():
        raise FileNotFoundError(f"'{p}' not found.")
    return p


def _is_loaded(p: Path) -> bool:
    model = loaded_model.current().get("model") or {}
    return bool(model.get("path")) and Path(model["path"]).resolve() == p.resolve()


def checkpoint_info(p: Path) -> dict[str, Any]:
    """Classes, training args and saved epoch / metrics of a .pt checkpoint (cached by mtime + size)."""
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    with _info_lock:
        if key in _info_cache:
            return _info_cache[key]
    info: dict[str, Any] = {"path": str(p), "format": p.suffix.lower().lstrip("."), "loaded_in_test": _is_loaded(p)}
    if p.suffix.lower() == ".pt":
        import torch  # heavy: only when asked
        try:
            ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        except Exception as exc:
            logger.warning("Could not read checkpoint %s: %s", p, exc)
            raise ValueError(f"Could not read '{p.name}': {exc}")
        if isinstance(ckpt, dict):
            model = ckpt.get("ema") or ckpt.get("model")
            names = getattr(model, "names", None) or {}
            if isinstance(names, (list, tuple)):
                names = dict(enumerate(names))
            info["class_names"] = [names[k] for k in sorted(names)]
            ta = ckpt.get("train_args") or {}
            info["train_args"] = {k: ta.get(k) for k in ("data", "model", "epochs", "imgsz", "batch") if k in ta}
            info["checkpoint"] = checkpoint_epoch_info(ckpt)
            info["date"] = ckpt.get("date")
            info["task"] = getattr(model, "task", None) or ta.get("task")
        del ckpt
    with _info_lock:
        _info_cache[key] = info
    return info


def rename(p: Path, new_name: str) -> dict[str, Any]:
    """Rename within the same folder; the extension stays."""
    new_name = (new_name or "").strip()
    if not new_name.lower().endswith(p.suffix.lower()):
        new_name += p.suffix
    if not NAME_RE.match(new_name) or new_name.startswith("."):
        raise ValueError("Use letters, digits, '_', '-' or '.' in the new name.")
    target = p.with_name(new_name)
    if target.exists():
        raise FileExistsError(f"'{new_name}' already exists in this folder.")
    if _is_loaded(p):
        raise ValueError("This model is loaded in the Test tab — unload it first.")
    p.rename(target)
    logger.info("Renamed model %s -> %s", p, target)
    return {"path": str(target), "name": target.name}


def delete(p: Path, root: Path) -> dict[str, Any]:
    """Delete one model file that lies under the scanned folder."""
    if root.resolve() not in p.resolve().parents:
        raise ValueError("The file is not inside the scanned folder.")
    if _is_loaded(p):
        loaded_model.unload()
    p.unlink()
    logger.info("Deleted model file %s", p)
    return {"deleted": str(p)}
