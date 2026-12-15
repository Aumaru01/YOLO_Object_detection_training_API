"""Export ONNX tab: 1. give a .pt path  2. choose options  3. convert
4. verify the .onnx with onnxruntime  5. download / test it.
"""


from __future__ import annotations

import io
import logging
import time
import zipfile

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.config import PROJECT_DIR
from app.model_export.checkpoint_metadata import checkpoint_metadata
from app.model_export.export_paths import existing_exports, resolve_pt_path
from app.model_export.export_runner import export_lock, run_export, running_export
from app.schemas.model_export import ExportBody

logger = logging.getLogger("model_export")
router = APIRouter(prefix="/export", tags=["UI: model export"])


@router.get("/inspect")
def inspect(path: str = Query(...)):
    """Checkpoint info + any exports that already sit next to it."""
    pt = resolve_pt_path(path)
    return {"model": checkpoint_metadata(pt), "existing": existing_exports(pt), "busy": bool(running_export)}

@router.get("/status")
def status():
    """Whether an export is running right now."""
    return {"busy": bool(running_export), "running": dict(running_export) or None}

@router.post("/onnx")
async def export_onnx(body: ExportBody):
    """Convert a .pt to ONNX (written next to it as <name>.onnx, replacing an older one)."""
    pt = resolve_pt_path(body.path)
    device = body.device.strip() or "cpu"
    if body.half and not device.startswith("cuda"):
        raise HTTPException(400, "FP16 (half) export needs a CUDA device — choose a GPU or turn FP16 off.")
    if body.half and body.dynamic:
        raise HTTPException(400, "FP16 and dynamic axes can't be combined — turn one of them off.")
    if not export_lock.acquire(blocking=False):
        raise HTTPException(409, f"Another export is running ({running_export.get('path', '?')}). Try again when it finishes.")
    try:
        running_export.update(path=str(pt), started=time.strftime("%Y-%m-%d %H:%M:%S"))
        logger.info("Exporting %s to ONNX%s", pt, " + OpenVINO" if body.openvino else "")
        res = await run_in_threadpool(run_export, pt, body.model_copy(update={"device": device}))
        res["existing"] = existing_exports(pt)
        return res
    finally:
        running_export.clear()
        export_lock.release()

@router.get("/download")
def download(path: str = Query(...)):
    """Download an exported .onnx file, or an OpenVINO folder as a zip."""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_DIR / p
    if p.is_file() and p.suffix.lower() == ".onnx":
        return FileResponse(p, filename=p.name, media_type="application/octet-stream")
    if p.is_dir() and p.name.endswith("_openvino_model"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    zf.write(f, f"{p.name}/{f.relative_to(p).as_posix()}")
        buf.seek(0)
        return StreamingResponse(buf, media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{p.name}.zip"'})
    raise HTTPException(404, "Only exported .onnx files or *_openvino_model folders can be downloaded.")
