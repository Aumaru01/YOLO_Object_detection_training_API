"""The API's job queue instance and job lookup helpers.
"""


import logging

from fastapi import HTTPException

from app.jobs.job_queue import JobQueue
from app.jobs.job_record import JobRecord
from app.schemas.jobs import JobDetail, JobStatus

logger = logging.getLogger("api_log")

job_queue = JobQueue()


def busy_dataset_paths() -> list[str]:
    return [
        r.dataset_path for r in job_queue.all_jobs()
        if r.status in ("queued", "started") and r.dataset_path
    ]


def job_to_detail(record: JobRecord) -> JobDetail:
    status = JobStatus(record.status)
    return JobDetail(
        job_id=record.job_id,
        job_name=record.job_name,
        status=status,
        message=f"Job {status.value}",
        created_at=record.created_at,
        started_at=record.started_at,
        ended_at=record.ended_at,
        result=record.result if status == JobStatus.FINISHED else None,
        error=record.error,
    )


def fetch_job(job_id: str) -> JobRecord:
    """Fetch a job record, raising 404 if it doesn't exist."""
    record = job_queue.get(job_id)
    if record is None:
        logger.warning("Job lookup failed — id=%s not found.", job_id)
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' not found (wrong id or never existed).",
        )
    return record
