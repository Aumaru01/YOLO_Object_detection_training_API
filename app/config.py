"""Project paths and shared constants.

Data folders (dataset/, models/, logs/, .cache/) live at the project root,
next to the app/ package.
"""


import os

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset"    # default dataset root; Roboflow downloads go here too
MODEL_DIR = PROJECT_DIR / "models"       # trained runs: models/<job_name>/
LOG_DIR = PROJECT_DIR / "logs"
API_LOG_FILE = LOG_DIR / "api.log"
JOBS_LOG_DIR = LOG_DIR / "jobs"          # per-job record, worker log and live progress
CACHE_DIR = PROJECT_DIR / ".cache"
THUMB_DIR = CACHE_DIR / "thumbs"
UPLOAD_DIR = CACHE_DIR / "uploads"
SETTINGS_FILE = Path(os.environ.get("YOLO_UI_SETTINGS", PROJECT_DIR / "ui_settings.json"))
WEB_DIR = PROJECT_DIR / "web"            # the web UI (served at /ui)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = ("train", "val", "test")

API_HOST = "0.0.0.0"
API_PORT = 1234
