"""Training monitor data for one job: progress, result plots, worker log.
"""


import json

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.api.job_lookup import fetch_job, job_queue, job_to_detail
from app.jobs.job_files import job_log_file, job_progress_file
from app.jobs.result_plots import PLOT_NAMES, PLOT_SPLITS, job_model_dir, job_plots

router = APIRouter()


@router.get("/jobs/{job_id}/monitor")
def get_job_monitor(job_id: str):
    """Everything the UI's training monitor needs for one job: status, process
    info, live training progress (epoch, batch, losses, metric history), and
    the current size of its log (fetch text via GET /jobs/{job_id}/logs)."""
    record = fetch_job(job_id)
    detail = job_to_detail(record).model_dump(mode="json")

    progress = None
    progress_path = job_progress_file(job_id)
    if progress_path.exists():
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            progress = None  # mid-write; the next poll picks it up

    process = record.process
    log_path = job_log_file(job_id)
    detail.update(
        source="roboflow" if record.roboflow else "local",
        training=record.training,
        dataset_path=record.dataset_path,
        output_path=record.output_path,
        position=job_queue.position(job_id),
        process={
            "pid": record.pid,
            "alive": bool(process is not None and process.is_alive()),
            "exitcode": record.exitcode,
        },
        progress=progress,
        plots=job_plots(record) if record.status in ("finished", "failed", "canceled") else [],
        log_size=log_path.stat().st_size if log_path.exists() else 0,
    )
    return detail


@router.get("/jobs/{job_id}/plot")
def get_job_plot(
    job_id: str,
    split: str = Query(..., description="val, test or train"),
    name: str = Query(..., description="e.g. confusion_matrix_normalized.png"),
):
    """One result plot (PNG) from the job's model folder."""
    record = fetch_job(job_id)
    if split not in PLOT_SPLITS or name not in PLOT_NAMES:
        raise HTTPException(status_code=400, detail="Unknown plot.")
    path = job_model_dir(record) / split / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"{split}/{name} not found for this job.")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@router.get("/jobs/{job_id}/logs")
def get_job_logs(
    job_id: str,
    offset: int = Query(-1, description="Byte offset to read from; -1 = the last max_bytes of the log."),
    max_bytes: int = Query(256_000, ge=1, le=5_000_000),
):
    """Incrementally read a job's worker output (stdout/stderr). Poll with the
    returned next_offset to tail it."""
    fetch_job(job_id)
    path = job_log_file(job_id)
    if not path.exists():
        return {"offset": 0, "next_offset": 0, "size": 0, "text": ""}
    size = path.stat().st_size
    start = max(0, size - max_bytes) if offset < 0 else min(offset, size)
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(max_bytes)
    return {
        "offset": start,
        "next_offset": start + len(data),
        "size": size,
        "text": data.decode("utf-8", errors="replace"),
    }
