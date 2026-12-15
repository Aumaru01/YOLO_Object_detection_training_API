"""Job status, cancel, and the queue overview.
"""


import logging

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from app.api.job_lookup import fetch_job, job_queue, job_to_detail
from app.inference import loaded_model
from app.jobs import project_files
from app.jobs.result_plots import job_model_dir
from app.schemas.jobs import JobDetail, JobResponse, JobStatus, QueueInfo

logger = logging.getLogger("api_log")
router = APIRouter()


@router.get("/jobs/{job_id}", response_model=JobDetail)
def get_job_status(job_id: str):
    """Check the status of a specific job."""
    record = fetch_job(job_id)
    detail = job_to_detail(record)
    logger.info("Job %s [%s] -> %s", job_id, detail.job_name, detail.status.value)
    return detail


@router.delete("/jobs/{job_id}", response_model=JobResponse)
def cancel_job(job_id: str):
    """Cancel a queued or running job."""
    record = fetch_job(job_id)
    status = record.status

    if status not in ("queued", "started"):
        raise HTTPException(status_code=400, detail=f"Job is already '{status}', cannot cancel.")

    job_queue.cancel(job_id)
    message = (
        "Job canceled (removed from queue)."
        if status == "queued"
        else "Job canceled (worker process terminated)."
    )
    logger.info("Job %s [%s] canceled (was %s).", job_id, record.job_name, status)

    return JobResponse(
        job_id=job_id,
        job_name=record.job_name,
        status=JobStatus.CANCELED,
        message=message,
    )


@router.delete("/jobs/{job_id}/project")
def delete_project(job_id: str, cancel: bool = Query(False, description="Cancel the job first if it is queued or running.")):
    """Delete a job's project: its output folder (weights, plots) and logs/jobs/{job_id}/.
    Use it for a run that trained badly or was canceled."""
    record = fetch_job(job_id)
    if record.status in project_files.ACTIVE:
        if not cancel:
            raise HTTPException(409, f"Job is still {record.status} — cancel it first.")
        job_queue.cancel(job_id)
        if not project_files.wait_until_stopped(record):
            raise HTTPException(409, "The worker process is still stopping — try again in a moment.")
    folder = job_model_dir(record).resolve()
    model = loaded_model.current().get("model") or {}
    if model.get("path") and folder in Path(model["path"]).resolve().parents:
        loaded_model.unload()   # don't keep testing a model whose files are gone
    if job_queue.remove(job_id) is None:
        raise HTTPException(409, "Job is busy — try again in a moment.")
    try:
        result = project_files.delete_project(record)
    except OSError as exc:
        raise HTTPException(500, f"Could not delete all files: {exc}")
    logger.info("Job %s [%s] project deleted.", job_id, record.job_name)
    return result


@router.get("/queue", response_model=QueueInfo)
def get_queue_info():
    """Get current queue status and all jobs."""
    records = job_queue.all_jobs()
    counts = {"queued": 0, "started": 0, "finished": 0, "failed": 0}
    for record in records:
        if record.status in counts:
            counts[record.status] += 1

    return QueueInfo(jobs=[job_to_detail(r) for r in records], **counts)
