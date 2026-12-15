"""Weights offered in the Train tab's model picker.
"""


from __future__ import annotations

from app.config import MODEL_DIR, PROJECT_DIR


# Pretrained checkpoints ultralytics can download by name.
PRETRAINED_SUGGESTIONS = [
    f"{family}{size}.pt"
    for family in ("yolo26", "yolo11", "yolov8")
    for size in ("n", "s", "m", "l", "x")
]


def available_models() -> dict:
    """Local .pt weights (project root + trained models) and downloadable pretrained names."""
    local = [{"value": p.name, "label": p.name, "kind": "local"} for p in sorted(PROJECT_DIR.glob("*.pt"))]
    trained = []
    if MODEL_DIR.is_dir():
        for p in sorted(MODEL_DIR.glob("*/**/weights/*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
            rel = p.relative_to(MODEL_DIR)
            trained.append({"value": str(p), "label": rel.as_posix(), "kind": "trained"})
    local_names = {m["value"] for m in local}
    pretrained = [{"value": n, "label": n, "kind": "pretrained"} for n in PRETRAINED_SUGGESTIONS if n not in local_names]
    return {"models": local + trained + pretrained}
