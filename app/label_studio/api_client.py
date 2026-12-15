"""Push tasks straight into a Label Studio instance via its REST API.
"""


from __future__ import annotations

import logging

from typing import Any, Optional

from app.datasets.dataset_model import Dataset
from app.datasets.errors import DatasetError
from app.label_studio.labeling_config import label_config

logger = logging.getLogger("label_studio")


def _auth_header(session: Any, base: str, token: str) -> dict[str, str]:
    """Legacy tokens use 'Token <t>'; personal access tokens (JWT refresh
    tokens, Label Studio >= 1.17) are exchanged for a short-lived access token."""
    token = token.strip()
    if token.startswith("eyJ"):
        r = session.post(f"{base}/api/token/refresh", json={"refresh": token}, timeout=30)
        if r.status_code != 200:
            raise DatasetError(f"Label Studio rejected the personal access token ({r.status_code}): {r.text[:300]}")
        return {"Authorization": f"Bearer {r.json()['access']}"}
    return {"Authorization": f"Token {token}"}


def push(
    ds: Dataset,
    tasks: list[dict[str, Any]],
    ls_url: str,
    token: str,
    title: str,
    mode: str,
    storage_path: Optional[str] = None,
) -> dict[str, Any]:
    import requests

    base = ls_url.rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise DatasetError("Label Studio URL must start with http:// or https://")
    s = requests.Session()
    try:
        s.headers.update(_auth_header(s, base, token))
        r = s.post(
            f"{base}/api/projects",
            json={"title": title[:50], "label_config": label_config(ds.class_names),
                  "description": f"Imported from YOLO dataset '{ds.id}'"},
            timeout=60,
        )
        if r.status_code not in (200, 201):
            raise DatasetError(f"Creating the Label Studio project failed ({r.status_code}): {r.text[:300]}", 502)
        project = r.json()
        pid = project["id"]

        warnings: list[str] = []
        if mode == "local_files" and storage_path:
            r = s.post(
                f"{base}/api/storages/localfiles",
                json={"project": pid, "path": storage_path, "use_blob_urls": True,
                      "title": f"{ds.name} images", "regex_filter": ""},
                timeout=60,
            )
            if r.status_code not in (200, 201):
                warnings.append(
                    f"Couldn't add the Local Files storage ({r.status_code}: {r.text[:200]}). Add it in "
                    "Project Settings > Cloud Storage so Label Studio may serve the images."
                )

        for i in range(0, len(tasks), 500):
            chunk = tasks[i: i + 500]
            r = s.post(f"{base}/api/projects/{pid}/import", json=chunk, timeout=600)
            if r.status_code not in (200, 201):
                raise DatasetError(
                    f"Project {pid} was created but importing tasks {i}-{i + len(chunk)} failed "
                    f"({r.status_code}): {r.text[:300]}", 502,
                )
    except requests.RequestException as exc:
        raise DatasetError(f"Could not reach Label Studio at {base}: {exc}", 502)
    logger.info("Pushed %d tasks of %s to Label Studio project %s", len(tasks), ds.id, pid)
    return {"project_id": pid, "project_url": f"{base}/projects/{pid}", "tasks": len(tasks), "warnings": warnings}
