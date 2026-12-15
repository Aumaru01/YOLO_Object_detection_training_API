"""Zip of tasks.json + label_config.xml + instructions, to import by hand.
"""


from __future__ import annotations

import io
import json
import zipfile

from typing import Any, Optional

from app.datasets.dataset_model import Dataset
from app.label_studio.labeling_config import label_config


def export_zip(ds: Dataset, tasks: list[dict[str, Any]], mode: str, document_root: Optional[str]) -> bytes:
    readme = f"""Label Studio export of '{ds.id}'
{len(tasks)} tasks, {len(ds.class_names)} classes.

How to import into Label Studio
-------------------------------
1. Create a project. In Settings > Labeling Interface > Code, paste label_config.xml.
2. Data Import > Upload Files > choose tasks.json.
"""
    if mode == "url":
        readme += """
Images are referenced by URL on the training API server, so the browser you
use for Label Studio must be able to reach that server (and if Label Studio is
served over HTTPS, the API must be too, or the browser blocks the images).
"""
    else:
        readme += f"""
Images use Label Studio local-file serving. Start Label Studio with:
    LOCAL_FILES_SERVING_ENABLED=true
    LOCAL_FILES_DOCUMENT_ROOT={document_root}
and add a Local Files storage in the project (Settings > Cloud Storage) whose
path is (or contains) the dataset's image folder. Don't sync it — the tasks
from tasks.json already reference the files.
"""
    readme += """
When labeling is done, export from Label Studio as "YOLO" and import that zip in
the training UI (Datasets > Import) to train on the corrected labels.
"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("tasks.json", json.dumps(tasks, ensure_ascii=False, indent=1))
        zf.writestr("label_config.xml", label_config(ds.class_names))
        zf.writestr("classes.txt", "\n".join(ds.class_names) + "\n")
        zf.writestr("README.txt", readme)
    return buf.getvalue()
