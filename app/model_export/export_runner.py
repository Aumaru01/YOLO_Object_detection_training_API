"""Run one export in a separate Python process (so it can't leak memory/CUDA
state into the API) and collect its result and console log.
"""


from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time

from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.config import PROJECT_DIR
from app.model_export.export_paths import file_entry
from app.model_export.onnx_verify import verify_onnx
from app.schemas.model_export import ExportBody

EXPORT_TIMEOUT_S = 30 * 60
MAX_LOG_CHARS = 60_000
export_lock = threading.Lock()   # one export at a time
running_export: dict[str, Any] = {}


def run_export(pt: Path, body: ExportBody) -> dict[str, Any]:
    args = {
        "path": str(pt), "imgsz": body.imgsz, "dynamic": body.dynamic, "simplify": body.simplify,
        "half": body.half, "opset": body.opset, "batch": body.batch, "device": body.device,
        "openvino": body.openvino,
    }
    t0 = time.perf_counter()
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "app.model_export.export_subprocess", json.dumps(args)],
            cwd=str(PROJECT_DIR), env=env, capture_output=True, text=True, timeout=EXPORT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(504, f"Export took longer than {EXPORT_TIMEOUT_S // 60} minutes and was stopped.")
    log = (proc.stdout or "") + (proc.stderr or "")
    result: dict[str, Any] = {}
    for line in reversed(log.splitlines()):
        if line.startswith("__EXPORT_RESULT__"):
            result = json.loads(line[len("__EXPORT_RESULT__"):])
            break
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    log = "\n".join(l for l in log.splitlines() if not l.startswith("__EXPORT_RESULT__"))
    if len(log) > MAX_LOG_CHARS:
        log = "…(truncated)…\n" + log[-MAX_LOG_CHARS:]
    elapsed = round(time.perf_counter() - t0, 1)
    if proc.returncode != 0 or not result.get("onnx"):
        err = result.get("error") or f"exit code {proc.returncode}"
        return {"ok": False, "error": err, "log": log, "seconds": elapsed}

    onnx = Path(result["onnx"])
    src_m = pt.stat().st_mtime
    res: dict[str, Any] = {
        "ok": True,
        "seconds": elapsed,
        "source": str(pt),
        "options": args,
        "onnx": file_entry(onnx, src_m),
        "verify": verify_onnx(onnx),
        "log": log,
    }
    if result.get("openvino"):
        res["openvino"] = file_entry(Path(result["openvino"]), src_m)
    if result.get("openvino_error"):
        res["openvino_error"] = result["openvino_error"]
    return res
