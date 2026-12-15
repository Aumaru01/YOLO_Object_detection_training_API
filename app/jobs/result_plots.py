"""Result plots ultralytics writes for a job (confusion matrix, PR/F1 curves, ...).
"""


from pathlib import Path

from app.config import MODEL_DIR
from app.jobs.job_record import JobRecord


PLOT_SPLITS = ("val", "test", "train")  # evaluate() on val/test; train/ = end-of-training validation
PLOT_NAMES = (
    "confusion_matrix_normalized.png", "confusion_matrix.png", "results.png",
    "BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png",
)


def job_model_dir(record: JobRecord) -> Path:
    model_dir = (record.result or {}).get("model_dir") if isinstance(record.result, dict) else None
    if model_dir:
        return Path(model_dir)
    return Path(record.output_path, record.job_name) if record.output_path else MODEL_DIR / record.job_name


def job_plots(record: JobRecord) -> list[dict]:
    base = job_model_dir(record)
    plots = []
    for split in PLOT_SPLITS:
        for name in PLOT_NAMES:
            p = base / split / name
            try:
                st = p.stat()
            except OSError:
                continue
            plots.append({"split": split, "name": name, "mtime": int(st.st_mtime),
                          "url": f"/jobs/{record.job_id}/plot?split={split}&name={name}&v={int(st.st_mtime)}"})
    return plots
