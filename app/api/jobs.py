"""Job status, cancel, and the queue overview.
"""


import logging

from fastapi import APIRouter, HTTPException

from app.api.job_lookup import fetch_job, job_queue, job_to_detail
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


@router.get("/queue", response_model=QueueInfo)
def get_queue_info():
    """Get current queue status and all jobs."""
    records = job_queue.all_jobs()
    counts = {"queued": 0, "started": 0, "finished": 0, "failed": 0}
    for record in records:
        if record.status in counts:
            counts[record.status] += 1

    return QueueInfo(jobs=[job_to_detail(r) for r in records], **counts)
