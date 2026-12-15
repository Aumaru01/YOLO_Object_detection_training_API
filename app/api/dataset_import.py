"""Import a dataset: zip upload, or a folder already on the server.
"""


from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from app.api.errors import http_call
from app.config import UPLOAD_DIR
from app.datasets import dataset_import, paths
from app.schemas.dataset_requests import ImportFolderBody

router = APIRouter(tags=["UI: datasets"])


@router.post("/datasets/import/upload")
async def import_upload(
    request: Request,
    name: str = Query(...),
    group: str = Query(""),
):
    """Import a YOLO dataset from a zip file sent as the raw request body
    (Content-Type: application/zip). Accepts Label Studio / Roboflow YOLO exports."""
    http_call(paths.validate_name, name, "dataset name")
    http_call(paths.validate_group, group)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = UPLOAD_DIR / f"{uuid.uuid4().hex}.zip"
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        if tmp.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Empty upload.")
        return await run_in_threadpool(http_call, dataset_import.import_zip, tmp, name, group)
    finally:
        tmp.unlink(missing_ok=True)

@router.post("/datasets/import/folder")
def import_folder(body: ImportFolderBody):
    """Import a dataset folder already on the server (copied, or symlinked)."""
    return http_call(dataset_import.import_folder, body.source_path, body.name, body.group, body.mode)
