"""GET/PUT/DELETE /settings — the dataset root the UI works in.
"""


from __future__ import annotations

from fastapi import APIRouter, Query

from app.api.errors import http_call
from app.datasets import dataset_root
from app.schemas.dataset_requests import RootBody

router = APIRouter(tags=["UI: datasets"])


@router.get("/settings")
def get_settings():
    """Current dataset root and the list of known roots."""
    return dataset_root.get_settings()

@router.put("/settings/root")
def set_root(body: RootBody):
    """Switch the folder the UI works in (added to the known roots if new)."""
    return http_call(dataset_root.set_root, body.path)

@router.delete("/settings/root")
def forget_root(path: str = Query(...)):
    """Remove a root from the known list (files are not touched)."""
    return http_call(dataset_root.forget_root, path)
