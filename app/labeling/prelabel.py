"""Suggest boxes for an image with the model loaded in the Test tab."""

from __future__ import annotations

from collections import Counter
from typing import Any

from app.datasets.dataset_model import Dataset
from app.datasets.image_files import image_path
from app.inference import loaded_model


def suggest_boxes(ds: Dataset, folder_key: str, rel: str, conf: float) -> dict[str, Any]:
    """Detections mapped to the dataset's classes by name; other names are reported."""
    img = image_path(ds, folder_key, rel)
    result = loaded_model.predict(img.read_bytes(), conf, 0.7, None)
    index = {n: i for i, n in enumerate(ds.class_names)}
    boxes, unmatched = [], Counter()
    for d in result["detections"]:
        if d["name"] not in index:
            unmatched[d["name"]] += 1
            continue
        boxes.append({"cls": index[d["name"]], "x": d["x"], "y": d["y"], "w": d["w"], "h": d["h"], "conf": d["conf"]})
    return {
        "model": result["model"],
        "boxes": boxes,
        "unmatched": [{"name": n, "count": c} for n, c in unmatched.most_common()],
    }
