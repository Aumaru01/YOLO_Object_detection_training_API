"""Turn domain errors into HTTP errors.
"""


from __future__ import annotations

from typing import Callable, Optional

from fastapi import HTTPException

from app.datasets.dataset_loader import get_dataset
from app.datasets.dataset_model import Dataset
from app.datasets.dataset_root import root_for
from app.datasets.errors import DatasetError


def require_dataset(dataset_id: str, root: Optional[str] = None) -> Dataset:
    try:
        return get_dataset(dataset_id, root_for(root) if root else None)
    except DatasetError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc))


def http_call(fn: Callable, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except DatasetError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
