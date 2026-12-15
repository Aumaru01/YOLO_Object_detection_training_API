"""Cheap metadata from a .pt checkpoint (no model build).
"""


from __future__ import annotations

import time

from pathlib import Path
from typing import Any

from app.inference.checkpoint_info import checkpoint_epoch_info


def checkpoint_metadata(pt: Path) -> dict[str, Any]:
    """Cheap metadata from the checkpoint (no model build)."""
    info: dict[str, Any] = {"path": str(pt), "name": pt.name, "size": pt.stat().st_size,
                            "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(pt.stat().st_mtime))}
    try:
        import torch
        ckpt = torch.load(str(pt), map_location="cpu", weights_only=False)
        ta = ckpt.get("train_args") or {}
        info["imgsz"] = ta.get("imgsz")
        info["train_data"] = ta.get("data")
        model = ckpt.get("ema") or ckpt.get("model")
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            info["class_names"] = [names[k] for k in sorted(names)]
        elif names:
            info["class_names"] = list(names)
        info["task"] = getattr(model, "task", None)
        info["checkpoint"] = checkpoint_epoch_info(ckpt)
    except Exception as exc:  # metadata is a nice-to-have
        info["error"] = f"Couldn't read checkpoint metadata: {exc}"
    return info
