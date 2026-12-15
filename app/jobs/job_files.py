"""Per-job artifacts read by the UI's training monitor:
  logs/jobs/{job_id}/job.json       persisted job record (survives API restarts)
  logs/jobs/{job_id}/train.log      the worker process's full stdout/stderr
  logs/jobs/{job_id}/progress.json  live training progress (epoch, losses, metrics)
"""


from pathlib import Path

from app.config import JOBS_LOG_DIR

JOBS_LOG_DIR.mkdir(parents=True, exist_ok=True)


def job_dir(job_id: str) -> Path:
    return JOBS_LOG_DIR / job_id


def job_log_file(job_id: str) -> Path:
    return job_dir(job_id) / "train.log"


def job_progress_file(job_id: str) -> Path:
    return job_dir(job_id) / "progress.json"
