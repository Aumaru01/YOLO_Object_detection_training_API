"""Check an exported .onnx with onnxruntime (shapes, labels, CPU timing).
"""


from __future__ import annotations

import json
import time

from pathlib import Path
from typing import Any


def verify_onnx(path: Path) -> dict[str, Any]:
    """Open the exported file with onnxruntime and run one dummy inference."""
    out: dict[str, Any] = {"ok": False}
    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        ins, outs = sess.get_inputs(), sess.get_outputs()
        out["inputs"] = [{"name": i.name, "shape": i.shape, "type": i.type} for i in ins]
        out["outputs"] = [{"name": o.name, "shape": o.shape, "type": o.type} for o in outs]
        meta = sess.get_modelmeta().custom_metadata_map or {}
        out["metadata"] = {k: meta[k] for k in ("description", "task", "imgsz", "batch", "stride", "date", "version") if k in meta}
        names = meta.get("names")
        if names:
            import ast
            try:
                d = ast.literal_eval(names)
                out["class_names"] = [d[k] for k in sorted(d)] if isinstance(d, dict) else list(d)
            except Exception:
                pass
        shape = [d if isinstance(d, int) else None for d in ins[0].shape]
        imgsz = json.loads(meta["imgsz"]) if "imgsz" in meta else [640, 640]
        shape = [shape[0] or 1, shape[1] or 3, shape[2] or imgsz[0], shape[3] or imgsz[1]]
        dtype = np.float16 if "float16" in ins[0].type else np.float32
        x = np.zeros(shape, dtype=dtype)
        sess.run(None, {ins[0].name: x})  # warm-up
        t0 = time.perf_counter()
        sess.run(None, {ins[0].name: x})
        out["cpu_inference_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["ok"] = True
    except Exception as exc:
        out["error"] = str(exc)
    return out
