"""A training project = one job's output folder (models/{job_name}/ or {output_path}/{job_name}/).

Find the weights to test (``{name}.pt``, else the newest ``best.pt``, searched
recursively), list the projects, and delete one (folder + job record + logs).
"""


from __future__ import annotations

import logging
import shutil
import time

from pathlib import Path
from typing import Any, Iterable, Optional

from app.config import MODEL_DIR
from app.jobs.job_files import job_dir
from app.jobs.job_record import JobRecord
from app.jobs.result_plots import job_model_dir

logger = logging.getLogger("api_log")

ACTIVE = ("queued", "started")


def find_weights(folder: Path, name: Optional[str] = None) -> Optional[Path]:
    """``{name}.pt`` anywhere under folder (preferred), else the newest ``best.pt``."""
    if not folder.is_dir():
        return None
    name = name or folder.name
    for pattern in (f"{name}.pt", "best.pt"):
        found = [p for p in folder.rglob(pattern) if p.is_file()]
        if found:
            return max(found, key=lambda p: p.stat().st_mtime)
    return None


def _project(folder: Path, record: Optional[JobRecord]) -> dict[str, Any]:
    name = record.job_name if record else folder.name
    weights = find_weights(folder, name)
    return {
        "name": name,
        "dir": str(folder),
        "job_id": record.job_id if record else None,
        "status": record.status if record else None,
        "weights": str(weights) if weights else None,
        "weights_kind": None if not weights else ("project" if weights.name == f"{name}.pt" else "best"),
        "modified": (weights or folder).stat().st_mtime,
    }


def list_projects(records: Iterable[JobRecord]) -> list[dict[str, Any]]:
    """Every project folder — from job records (any output_path) plus models/*/ — newest first."""
    by_dir: dict[str, dict[str, Any]] = {}
    for record in records:
        folder = job_model_dir(record)
        if folder.is_dir():
            by_dir[str(folder.resolve())] = _project(folder, record)
    if MODEL_DIR.is_dir():
        for folder in MODEL_DIR.iterdir():
            if folder.is_dir() and not folder.name.startswith(".") and str(folder.resolve()) not in by_dir:
                by_dir[str(folder.resolve())] = _project(folder, None)
    return sorted(by_dir.values(), key=lambda p: p["modified"], reverse=True)


def delete_project(record: JobRecord) -> dict[str, Any]:
    """Delete a finished / failed / canceled job's output folder and its logs/jobs/{id}/."""
    if record.status in ACTIVE:
        raise ValueError(f"Job is still {record.status} — cancel it first.")
    folder = job_model_dir(record)
    removed = []
    # job_model_dir() is always .../{job_name}; never remove anything that isn't.
    if folder.is_dir() and folder.name == record.job_name and not folder.is_symlink():
        shutil.rmtree(folder)
        removed.append(str(folder))
    logs = job_dir(record.job_id)
    if logs.is_dir():
        shutil.rmtree(logs)
        removed.append(str(logs))
    logger.info("Deleted project %s: %s", record.job_id, removed)
    return {"job_id": record.job_id, "removed": removed}


def wait_until_stopped(record: JobRecord, timeout: float = 20.0) -> bool:
    """After cancel(): wait for the worker process to exit (the dispatcher clears .process)."""
    end = time.monotonic() + timeout
    while record.process is not None and time.monotonic() < end:
        time.sleep(0.2)
    return record.process is None
