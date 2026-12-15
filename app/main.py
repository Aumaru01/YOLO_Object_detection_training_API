"""The FastAPI application: request logging, the API routers and the web UI.
Run it with:  python -m app
"""


import logging

from fastapi import FastAPI

from app.api import (
    dataset_images, dataset_import, dataset_pipeline, dataset_root, datasets, health, job_monitor, jobs,
    labeling, model_export, model_files, model_test, preprocess, system, training, web_ui,
)
from app.api.middleware import log_requests
from app.config import API_LOG_FILE
from app.logging_setup import configure_logging

configure_logging()
logging.getLogger("api_log").info("Logging initialised — file=%s", API_LOG_FILE)

app = FastAPI(
    title="YOLOv8 Training API",
    description="Submit, monitor, and manage YOLOv8 fine-tuning jobs via an in-process job queue.",
    version="1.0.0",
)
app.middleware("http")(log_requests)

for module in (
    dataset_root, datasets, dataset_import, dataset_pipeline, dataset_images, labeling, system,
    model_files, model_test, model_export, preprocess, training, jobs, job_monitor, health, web_ui,
):
    app.include_router(module.router)
web_ui.mount_web_ui(app)
