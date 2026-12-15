"""Submit training jobs (Roboflow download or an already-local dataset).
"""


import logging
import time

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.api.job_lookup import job_queue
from app.config import DATASET_DIR, MODEL_DIR
from app.datasets.paths import reject_windows_path
from app.schemas.jobs import JobResponse, JobStatus
from app.schemas.training import LocalTrainRequest, TrainRequest
from app.training.dataset_validation import validate_dataset

logger = logging.getLogger("api_log")
router = APIRouter()


NAME_PATTERN = r"^[a-zA-Z0-9_\-]+$"


def _generate_job_name() -> str:
    return f"job_{time.strftime('%Y%m%d_%H%M%S')}"


def _submit_job(
    job_name: str,
    training: dict,
    roboflow: Optional[dict],
    dataset_path: Optional[str] = None,
    output_path: Optional[str] = None,
) -> JobResponse:
    """Enqueue a job and build the submission response."""
    if job_queue.get(job_name) is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Job id '{job_name}' already exists. Choose a different name.",
        )

    record = job_queue.enqueue(
        job_id=job_name,
        job_name=job_name,
        training=training,
        roboflow=roboflow,
        dataset_path=dataset_path,
        output_path=output_path,
    )

    position = job_queue.position(job_name) or job_queue.pending_count()
    logger.info("Job %s [%s] queued (position %d).", record.job_id, job_name, position)

    return JobResponse(
        job_id=record.job_id,
        job_name=job_name,
        status=JobStatus.QUEUED,
        message=f"Training job '{job_name}' submitted to queue.",
        position=position,
    )


@router.post("/train_roboflow_data", response_model=JobResponse, status_code=202)
def train_roboflow_data(
    request: TrainRequest,
    job_name: Optional[str] = Query(
        None, description="Job name; auto-generated from a timestamp if omitted.", pattern=NAME_PATTERN,
    ),
    output_path: Optional[str] = Query(
        None, description="Filesystem path under which a {job_name}/ folder is created to store "
                          "the trained model + evaluation results; defaults to models/{job_name}/.",
    ),
):
    """Submit a training job that downloads its dataset from Roboflow."""
    job_name = job_name or _generate_job_name()
    if output_path:
        try:
            reject_windows_path(output_path, "output_path")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    model_output_dir = Path(output_path, job_name) if output_path else (MODEL_DIR / job_name)
    if (DATASET_DIR / job_name).exists() or model_output_dir.exists():
        raise HTTPException(
            status_code=409,
            detail=f"Job name '{job_name}' already exists. Choose a different name.",
        )

    return _submit_job(
        job_name,
        training=request.training.model_dump(),
        roboflow=request.roboflow.model_dump(),
        output_path=output_path,
    )


@router.post("/train_local_data", response_model=JobResponse, status_code=202)
def train_local_data(
    request: LocalTrainRequest,
    job_name: str = Query(
        ..., description="Job name; used as the model output folder (models/{job_name}/).", pattern=NAME_PATTERN,
    ),
    dataset_path: str = Query(
        ..., description="Filesystem path to an already-preprocessed dataset, trained in place (see README).",
    ),
    output_path: Optional[str] = Query(
        None, description="Filesystem path under which a {job_name}/ folder is created to store "
                          "the trained model + evaluation results; defaults to models/{job_name}/.",
    ),
):
    """Submit a training job that trains on an already-local dataset (no download)."""
    dataset_dir = Path(dataset_path)
    try:
        validate_dataset(dataset_dir)
        if output_path:
            reject_windows_path(output_path, "output_path")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    model_output_dir = Path(output_path, job_name) if output_path else (MODEL_DIR / job_name)
    if model_output_dir.exists():
        raise HTTPException(
            status_code=409,
            detail=f"Job name '{job_name}' already has trained model output. Choose a different name.",
        )

    return _submit_job(
        job_name,
        training=request.training.model_dump(),
        roboflow=None,
        dataset_path=str(dataset_dir),
        output_path=output_path,
    )
