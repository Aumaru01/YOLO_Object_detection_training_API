"""GET /health
"""


from fastapi import APIRouter

from app.api.job_lookup import job_queue

router = APIRouter()


@router.get("/health")
def health_check():
    """Health check — reports the in-process job queue status."""
    return {"status": "healthy", "worker": "running", "queue_size": job_queue.pending_count()}
