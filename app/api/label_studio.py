"""Send a dataset to Label Studio: export zip, direct push, labeling config.
"""


from __future__ import annotations

import re

from typing import Optional

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from app.api.errors import http_call, require_dataset
from app.label_studio import api_client, labeling_config, task_builder, zip_export
from app.schemas.label_studio import LabelStudioExportBody, LabelStudioPushBody

router = APIRouter(tags=["UI: datasets"])


def request_base_url(request: Request, explicit: Optional[str]) -> str:
    return (explicit or str(request.base_url)).rstrip("/")


@router.post("/datasets/labelstudio/export")
def labelstudio_export(body: LabelStudioExportBody, request: Request):
    """Download a zip with tasks.json (pre-annotated) + label_config.xml for Label Studio."""
    ds = require_dataset(body.id)
    tasks = http_call(
        task_builder.build_tasks, ds, body.folders, body.mode, request_base_url(request, body.api_base_url),
        body.document_root, body.as_predictions, body.include_unlabeled,
    )
    data = zip_export.export_zip(ds, tasks, body.mode, body.document_root)
    fname = re.sub(r"[^A-Za-z0-9_.-]+", "_", ds.id) + "_labelstudio.zip"
    return Response(
        data, media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"', "X-Task-Count": str(len(tasks))},
    )

@router.post("/datasets/labelstudio/push")
def labelstudio_push(body: LabelStudioPushBody, request: Request):
    """Create a Label Studio project (with matching labeling config) and import the tasks."""
    ds = require_dataset(body.id)
    tasks = http_call(
        task_builder.build_tasks, ds, body.folders, body.mode, request_base_url(request, body.api_base_url),
        body.document_root, body.as_predictions, body.include_unlabeled,
    )
    return http_call(api_client.push, ds, tasks, body.ls_url, body.token, body.title, body.mode, body.storage_path)

@router.get("/datasets/labelstudio/config")
def labelstudio_config(id: str = Query(...)):
    """The Label Studio labeling-interface XML for a dataset's classes."""
    return Response(labeling_config.label_config(require_dataset(id).class_names), media_type="application/xml")
