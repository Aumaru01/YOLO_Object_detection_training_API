"""Export subprocess: python -m app.model_export.export_subprocess '<json args>'
Prints one "__EXPORT_RESULT__{json}" line for the parent to read.
"""


from __future__ import annotations

import json
import sys

from typing import Any


def main(argv: list[str]) -> int:
    a = json.loads(argv[1])
    from ultralytics import YOLO

    out: dict[str, Any] = {}
    try:
        kw: dict[str, Any] = {"format": "onnx", "dynamic": a["dynamic"], "simplify": a["simplify"],
                              "half": a["half"], "batch": a["batch"], "device": a["device"]}
        if a.get("imgsz"):
            kw["imgsz"] = a["imgsz"]
        if a.get("opset"):
            kw["opset"] = a["opset"]
        # A fresh YOLO instance per format: fusing etc. from one export must not leak into the next.
        out["onnx"] = str(YOLO(a["path"]).export(**kw))
        if a.get("openvino"):
            try:
                ov_kw = {"format": "openvino", "dynamic": a["dynamic"], "half": a["half"], "batch": a["batch"]}
                if a.get("imgsz"):
                    ov_kw["imgsz"] = a["imgsz"]
                out["openvino"] = str(YOLO(a["path"]).export(**ov_kw))
            except Exception as exc:
                out["openvino_error"] = str(exc)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        out["error"] = str(exc)
    print("__EXPORT_RESULT__" + json.dumps(out), flush=True)
    return 0 if out.get("onnx") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
