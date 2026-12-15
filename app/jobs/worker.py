"""Entry point of a training worker subprocess: run one job, report the outcome.
"""


import logging
import os
import sys
import traceback

from typing import Any, Optional

from app.jobs.job_files import job_dir, job_log_file, job_progress_file
from app.jobs.log_stream import ThrottledProgressStream
from app.logging_setup import configure_logging

configure_logging()
logger = logging.getLogger("queue_worker_log")


def run_training_job(
    roboflow: Optional[dict[str, Any]],
    training: dict[str, Any],
    job_name: str,
    dataset_path: Optional[str] = None,
    output_path: Optional[str] = None,
    progress_file: Optional[str] = None,
) -> dict[str, Any]:
    """Execute a full training pipeline. Runs inside a worker subprocess.

    ``roboflow`` is None for jobs training on an already-local dataset —
    the pipeline then skips the download step entirely. ``dataset_path``,
    when given, points the backend at that filesystem location instead of
    the default dataset/{job_name}/ convention (used by local jobs).
    ``output_path``, when given, stores the trained model + evaluation
    results there instead of the default models/{job_name}/.
    """
    from app.training.trainer import YOLOTrainBackend  # torch / ultralytics: loaded in the worker only

    if roboflow is not None:
        logger.info("Job started — name=%s, source=roboflow, project=%s, epochs=%s",
                    job_name, roboflow["project_name"], training["epochs"])
        backend = YOLOTrainBackend(
            model=training["model"],
            job_name=job_name,
            api_key=roboflow["api_key"],
            workspace=roboflow["workspace"],
            project_name=roboflow["project_name"],
            version=roboflow["version"],
            dataset_format=roboflow["dataset_format"],
            output_path=output_path,
            progress_file=progress_file,
        )
        result = backend.run_pipeline_roboflow(train_params=training)
    else:
        logger.info("Job started — name=%s, source=local, dataset_path=%s, epochs=%s",
                    job_name, dataset_path, training["epochs"])
        backend = YOLOTrainBackend(
            model=training["model"], job_name=job_name,
            dataset_path=dataset_path, output_path=output_path,
            progress_file=progress_file,
        )
        result = backend.run_pipeline_local(train_params=training)

    logger.info("Job finished [%s] — result: %s", job_name, result)
    return result


def worker_entrypoint(
    roboflow: Optional[dict[str, Any]],
    training: dict[str, Any],
    job_name: str,
    dataset_path: Optional[str],
    output_path: Optional[str],
    result_queue: "multiprocessing.Queue",
    job_id: Optional[str] = None,
) -> None:
    """Run inside the spawned worker process and report the outcome back."""
    progress_file = None
    if job_id is not None:
        # Send everything this process prints (ultralytics progress bars,
        # torch warnings, our own log records) to the job's own log file.
        job_dir(job_id).mkdir(parents=True, exist_ok=True)
        log_fd = os.open(job_log_file(job_id), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        os.close(log_fd)
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(line_buffering=True)
            except (AttributeError, ValueError):
                pass
        sys.stdout = ThrottledProgressStream(sys.stdout)
        sys.stderr = ThrottledProgressStream(sys.stderr)
        progress_file = str(job_progress_file(job_id))
    try:
        result = run_training_job(
            roboflow, training, job_name, dataset_path, output_path, progress_file,
        )
    except Exception:
        logger.exception("Job failed [%s]", job_name)
        result_queue.put(("error", traceback.format_exc()))
        return
    result_queue.put(("ok", result))
