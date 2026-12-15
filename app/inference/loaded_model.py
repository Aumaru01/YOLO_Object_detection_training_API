"""The one model loaded for testing: load, unload, predict.
"""


from __future__ import annotations

import io
import logging
import threading
import time

from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from app.inference.checkpoint_info import checkpoint_epoch_info

logger = logging.getLogger("model_test")


class _Loaded:
    def __init__(self) -> None:
        self.model: Any = None
        self.info: Optional[dict[str, Any]] = None
        self.lock = threading.Lock()


_state = _Loaded()


def current() -> dict[str, Any]:
    """The currently loaded model, or {loaded: false}."""
    return {"loaded": _state.info is not None, "model": _state.info}


def _model_info(model: Any, path: Path, device: str, load_s: float) -> dict[str, Any]:
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names or []))
    train_args = {}
    ckpt = getattr(model, "ckpt", None)
    if isinstance(ckpt, dict):
        ta = ckpt.get("train_args") or {}
        train_args = {k: ta.get(k) for k in ("data", "epochs", "imgsz", "batch", "model") if k in ta}
    st = path.stat()
    return {
        "path": str(path),
        "name": path.name,
        "task": getattr(model, "task", None),
        "device": device,
        "class_names": [names[k] for k in sorted(names)],
        "num_classes": len(names),
        "imgsz": train_args.get("imgsz") or 640,
        "train_args": train_args,
        "checkpoint": checkpoint_epoch_info(ckpt),
        "file_size": st.st_size if path.is_file() else None,
        "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
        "load_seconds": round(load_s, 2),
        "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def load(path: Path, device: str) -> dict[str, Any]:
    """Load a weights file on ``device`` (replacing any loaded model)."""
    from ultralytics import YOLO
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise HTTPException(400, "CUDA isn't available on this server — choose cpu.")
    with _state.lock:
        _unload_locked()
        t0 = time.perf_counter()
        try:
            model = YOLO(str(path))
            # Warm-up so the first real image isn't slow (also validates the device).
            import numpy as np
            model.predict(np.zeros((64, 64, 3), dtype=np.uint8), device=device, verbose=False)
        except Exception as exc:
            logger.exception("Loading model %s failed", path)
            raise HTTPException(400, f"Could not load '{path.name}': {exc}")
        _state.model = model
        _state.info = _model_info(model, path, device, time.perf_counter() - t0)
    logger.info("Test model loaded: %s on %s", path, device)
    return {"loaded": True, "model": _state.info}


def unload() -> dict[str, Any]:
    """Free the loaded model (and its GPU memory)."""
    with _state.lock:
        _unload_locked()
    return {"loaded": False, "model": None}


def _unload_locked() -> None:
    if _state.model is None:
        return
    _state.model = None
    _state.info = None
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def predict(data: bytes, conf: float, iou: float, imgsz: Optional[int]) -> dict[str, Any]:
    """Run the loaded model on one encoded image."""
    from PIL import Image, ImageOps

    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        img = img.convert("RGB")
    except Exception:
        raise HTTPException(400, "Couldn't read the image (expected JPG, PNG, WebP or BMP).")
    with _state.lock:
        if _state.model is None:
            raise HTTPException(409, "No model loaded — load one first.")
        info = _state.info
        t0 = time.perf_counter()
        results = _state.model.predict(
            img, conf=conf, iou=iou, imgsz=imgsz or info["imgsz"], device=info["device"], verbose=False,
        )
        elapsed = (time.perf_counter() - t0) * 1000
    r = results[0]
    names = r.names
    detections = []
    if r.boxes is not None and len(r.boxes):
        for (x, y, w, h), c, p in zip(r.boxes.xywhn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            detections.append({"cls": int(c), "name": names.get(int(c), str(int(c))),
                               "conf": round(float(p), 4), "x": x, "y": y, "w": w, "h": h})
    detections.sort(key=lambda d: -d["conf"])
    return {
        "width": img.width,
        "height": img.height,
        "detections": detections,
        "speed_ms": {k: round(v, 1) for k, v in (r.speed or {}).items()},
        "total_ms": round(elapsed, 1),
        "model": info["name"],
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz or info["imgsz"],
    }
