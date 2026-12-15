"""
Label tab: upload images, edit boxes (synced to downstream copies), add
classes, delete images, and pre-label with the Test tab's model.
Images and their current boxes are listed by GET /datasets/images.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from app.api.errors import http_call, require_dataset
from app.labeling import image_upload, label_sync, prelabel
from app.labeling.class_add import add_class
from app.datasets.label_index import invalidate_cache
from app.schemas.labeling import AddClassBody, NewFolderBody, PrelabelBody, SaveLabelsBody

MAX_UPLOAD_BYTES = 50 * 1024 * 1024

router = APIRouter(prefix="/labeling", tags=["UI: labeling"])


@router.post("/folders")
def create_folder(body: NewFolderBody):
    """Create an empty labeled folder (images/ + labels/ + class list) under the dataset root."""
    return http_call(image_upload.create_folder, body.name, body.group, body.class_names)


@router.post("/upload")
async def upload_image(request: Request, id: str = Query(...), name: str = Query(..., description="Original file name")):
    """Add one image (raw request body) to a labeled folder's images/."""
    data = await request.body()
    if not data:
        raise HTTPException(400, "Empty upload.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large (max 50 MB).")
    ds = require_dataset(id)
    return await run_in_threadpool(http_call, image_upload.save_upload, ds, name, data)


@router.get("/copies")
def label_copies(id: str = Query(...), folder: str = Query(...), path: str = Query(...)):
    """Downstream copies (re-index / split) that saving or deleting this image also updates."""
    copies = http_call(label_sync.copies_of, require_dataset(id), folder, path)
    return {"copies": [c.describe() for c in copies]}


@router.put("/labels")
def save_labels(body: SaveLabelsBody):
    """Write the image's label file, and the same boxes into its downstream copies."""
    boxes = [b.model_dump() for b in body.boxes]
    return http_call(label_sync.save_labels, require_dataset(body.id), body.folder, body.path, boxes)


@router.delete("/image")
def delete_image(id: str = Query(...), folder: str = Query(...), path: str = Query(...)):
    """Delete an image and its label, here and in its downstream copies."""
    return http_call(label_sync.delete_image, require_dataset(id), folder, path)


@router.post("/classes")
def add_dataset_class(body: AddClassBody):
    """Append a class to the folder's class list (existing indices are unchanged)."""
    ds = require_dataset(body.id)
    names = http_call(add_class, ds.path, ds.class_names, body.name)
    invalidate_cache(ds.path)
    return {"class_names": names}


@router.post("/prelabel")
def prelabel_image(body: PrelabelBody):
    """Boxes suggested by the model loaded in the Test tab (not saved)."""
    return http_call(prelabel.suggest_boxes, require_dataset(body.id), body.folder, body.path, body.conf)
