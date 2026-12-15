"""Dataset list, detail and management. Dataset ids are paths relative to the
dataset root (e.g. "1.labeled/pea_all"), passed as the ``id`` query/body
field because they contain slashes.
"""


from __future__ import annotations

from fastapi import APIRouter, Query

from app.api.errors import http_call, require_dataset
from app.api.job_lookup import busy_dataset_paths
from app.datasets import build_info, class_rename, dataset_discovery, dataset_rename, dataset_root, label_index
from app.schemas.dataset_requests import DatasetIdBody, RenameClassesBody, RenameDatasetBody

router = APIRouter(tags=["UI: datasets"])


@router.get("/datasets")
def list_datasets():
    """All YOLO datasets found under the current dataset root (any depth)."""
    return {
        "base_dir": str(dataset_root.get_root()),
        "groups": dataset_discovery.list_groups(),
        "datasets": [dataset_discovery.summarize(d) for d in dataset_discovery.discover()],
    }

@router.get("/datasets/info")
def dataset_info(id: str = Query(...), refresh: bool = False):
    """Dataset summary plus the class index -> name table with instance counts."""
    ds = require_dataset(id)
    if refresh:
        label_index.invalidate_cache(ds.path)
    info = dataset_discovery.summarize(ds)
    info.update(label_index.class_stats(ds))
    return info

# -- management --------------------------------------------------------
@router.post("/datasets/rename")
def rename_dataset(body: RenameDatasetBody):
    """Rename a dataset folder. Symlinks / preprocess state / data.yaml 'path' that
    reference it are updated so prepared datasets built from it keep working."""
    ds = require_dataset(body.id)
    return http_call(dataset_rename.rename_dataset, ds, body.new_name, busy_dataset_paths())

@router.put("/datasets/classes")
def rename_classes(body: RenameClassesBody):
    """Rename classes (index order unchanged; label files untouched)."""
    ds = require_dataset(body.id)
    files = http_call(class_rename.rename_classes, ds, body.names)
    return {"updated_files": files, "names": body.names}

@router.post("/datasets/repair-yaml")
def repair_yaml(body: DatasetIdBody):
    """Point data.yaml 'path' at the dataset's current folder."""
    ds = require_dataset(body.id)
    return {"path": http_call(dataset_rename.repair_yaml_path, ds)}


@router.get("/datasets/details")
def dataset_details(id: str = Query(...)):
    """How a folder was built: summary, split counts and ratios (configured
    and actual), source folders, and run history from dataset_info.json."""
    return http_call(build_info.folder_details, require_dataset(id))
