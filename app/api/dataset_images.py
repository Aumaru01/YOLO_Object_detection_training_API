"""Image preview: paginated image list with boxes, and the image / thumbnail files.
"""


from __future__ import annotations

import logging

from typing import Optional

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from app.api.errors import http_call, require_dataset
from app.datasets import image_files, label_index

logger = logging.getLogger("ui_routes")
router = APIRouter(tags=["UI: datasets"])


@router.get("/datasets/images")
def dataset_images(
    id: str = Query(...),
    folder: str = Query(...),
    offset: int = Query(0, ge=0),
    limit: int = Query(60, ge=1, le=500),
    class_id: Optional[int] = Query(None),
    q: str = Query(""),
    unlabeled: bool = Query(False, description="Only images without a label file or with no boxes."),
):
    """A page of images in a dataset folder, each with its parsed YOLO boxes."""
    ds = require_dataset(id)
    return http_call(label_index.list_images, ds, folder, offset, limit, class_id, q, unlabeled)

@router.get("/datasets/file")
def dataset_file(
    ds: str = Query(..., description="Dataset id"),
    folder: str = Query(...),
    path: str = Query(...),
    thumb: bool = Query(False),
    root: Optional[str] = Query(None, description="Dataset root (a configured one); default: current."),
):
    """Serve an image (or a cached thumbnail) from a dataset folder.
    Also used as the image URL inside Label Studio tasks."""
    dataset = require_dataset(ds, root)
    img = http_call(image_files.image_path, dataset, folder, path)
    if thumb:
        try:
            return FileResponse(image_files.thumbnail(img), media_type="image/jpeg",
                                headers={"Cache-Control": "max-age=86400"})
        except Exception as exc:
            logger.warning("Thumbnail failed for %s: %s", img, exc)
    return FileResponse(img, headers={"Cache-Control": "max-age=3600"})
