"""Job status responses.
"""


from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel


class JobStatus(str, Enum):
    QUEUED = "queued"
    STARTED = "started"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELED = "canceled"


class JobResponse(BaseModel):
    """Returned when a job is submitted."""
    job_id: str
    job_name: str
    status: JobStatus
    message: str
    position: Optional[int] = None


class JobDetail(BaseModel):
    """Detailed job info for status checks."""
    job_id: str
    job_name: Optional[str] = None
    status: JobStatus
    message: str
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    result: Optional[dict] = None
    error: Optional[str] = None


class QueueInfo(BaseModel):
    """Current queue state."""
    queued: int
    started: int
    finished: int
    failed: int
    jobs: list[JobDetail]
