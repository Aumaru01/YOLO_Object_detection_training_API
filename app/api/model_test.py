"""Test tab: 1. give a weights path  2. load the model  3. send images, get detections.
"""


from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from app.api.job_lookup import job_queue
from app.inference import loaded_model
from app.jobs.project_files import list_projects
from app.inference.weights_path import resolve_weights_path
from app.schemas.model_test import LoadBody

MAX_IMAGE_BYTES = 30 * 1024 * 1024

router = APIRouter(prefix="/test", tags=["UI: model test"])


@router.get("/projects")
def projects():
    """Trained project folders, newest first, each with the weights to test:
    {name}.pt if present, else the newest best.pt (searched recursively)."""
    return {"projects": list_projects(job_queue.all_jobs())}


@router.get("/model")
def current_model():
    """The currently loaded model, or {loaded: false}."""
    return loaded_model.current()


@router.post("/load")
def load_model(body: LoadBody):
    """Load a weights file (replacing any loaded model)."""
    return loaded_model.load(resolve_weights_path(body.path), body.device.strip() or "cpu")


@router.post("/unload")
def unload_model():
    """Free the loaded model (and its GPU memory)."""
    return loaded_model.unload()


@router.post("/predict")
async def predict(
    request: Request,
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.7, ge=0.0, le=1.0),
    imgsz: Optional[int] = Query(None, ge=32, le=4096),
):
    """Run the loaded model on one image sent as the raw request body."""
    data = await request.body()
    if not data:
        raise HTTPException(400, "Empty image.")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image too large (max 30 MB).")
    return await run_in_threadpool(loaded_model.predict, data, conf, iou, imgsz)
