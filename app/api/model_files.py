"""Models tab: scan a folder for weights, read a checkpoint's info, rename / delete a file.
"""


from __future__ import annotations

import os

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from app.api.errors import http_call
from app.api.job_lookup import job_queue
from app.inference import loaded_model
from app.jobs import project_files
from app.jobs.result_plots import job_model_dir
from app.model_files import model_file_ops, model_scan, project_folder, project_package
from app.schemas.model_files import RenameModelBody

router = APIRouter(prefix="/model-files", tags=["UI: models"])


def _call(fn, *args):
    try:
        return http_call(fn, *args)
    except FileExistsError as exc:
        raise HTTPException(409, str(exc))
    except OSError as exc:   # permission denied, read-only share, ...
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")


@router.get("/scan")
async def scan(path: str = Query(..., description="Folder to search recursively (absolute or project-relative).")):
    """Every model file (.pt, .onnx, .engine, .torchscript) under the folder, newest first."""
    root = _call(model_scan.resolve_folder, path)
    return await run_in_threadpool(_call, model_scan.scan, root)


@router.get("/info")
async def info(path: str = Query(..., description="Absolute path of a model file.")):
    """Classes, training args and saved epoch / metrics of a checkpoint."""
    p = _call(model_file_ops.model_file, path)
    return await run_in_threadpool(_call, model_file_ops.checkpoint_info, p)


@router.post("/rename")
def rename(body: RenameModelBody):
    """Rename a model file in its folder (the extension is kept)."""
    return _call(model_file_ops.rename, _call(model_file_ops.model_file, body.path), body.new_name)


@router.delete("/file")
def delete(path: str = Query(...), root: str = Query(..., description="The scanned folder; the file must be inside it.")):
    """Delete one model file (unloads it from the Test tab first if loaded)."""
    p = _call(model_file_ops.model_file, path)
    return _call(model_file_ops.delete, p, _call(model_scan.resolve_folder, root))


@router.delete("/project")
def delete_project(
    root: str = Query(..., description="The scanned folder."),
    project: str = Query(..., description="Project path relative to root, as returned by /scan."),
):
    """Delete a whole project folder (all weights, plots, results). If it is a training
    job's output folder, the job's record and log are removed too. Refused while that job runs."""
    folder = _call(project_folder.project_folder, _call(model_scan.resolve_folder, root), project)
    real = folder.resolve()
    records = [r for r in job_queue.all_jobs() if job_model_dir(r).resolve() == real]
    busy = [r.job_id for r in records if r.status in project_files.ACTIVE]
    if busy:
        raise HTTPException(409, f"Job {', '.join(busy)} is still running or queued — cancel it in the Monitor tab first.")
    model = loaded_model.current().get("model") or {}
    if model.get("path") and real in Path(model["path"]).resolve().parents:
        loaded_model.unload()
    result = _call(project_folder.delete_folder, folder)
    jobs = []
    for record in records:
        if job_queue.remove(record.job_id) is not None:
            project_files.delete_project(record)   # folder is gone; removes logs/jobs/{id}/
            jobs.append(record.job_id)
    return {**result, "jobs_removed": jobs}


@router.get("/package/check")
def package_check(root: str = Query(...), project: str = Query(...)):
    """What the project's download package contains; onnx_exists=false means convert best.pt first."""
    folder = _call(project_package.package_folder, _call(model_scan.resolve_folder, root), project)
    return _call(project_package.check, folder)


@router.get("/package")
async def package_download(root: str = Query(...), project: str = Query(...)):
    """Zip: <project>/metrics results/*.png, <project>/<project>.onnx (best.onnx renamed), class_mapping.txt."""
    folder = _call(project_package.package_folder, _call(model_scan.resolve_folder, root), project)
    tmp = await run_in_threadpool(_call, project_package.build_zip, folder)
    return FileResponse(tmp, media_type="application/zip", filename=f"{folder.name}.zip",
                        background=BackgroundTask(os.unlink, tmp))
