"""Delete a whole project folder found by the Models tab scan.
"""


from __future__ import annotations

import logging
import shutil

from pathlib import Path
from typing import Any

from app.config import PROJECT_DIR
from app.datasets.dataset_root import get_root

logger = logging.getLogger("api_log")


def project_folder(root: Path, project: str) -> Path:
    """root/project — strictly inside the scanned folder, and not holding datasets or this app."""
    project = (project or "").strip().strip("/")
    if not project or "\\" in project or any(part in ("", ".", "..") for part in project.split("/")):
        raise ValueError("Invalid project name.")
    folder = (root / project)
    if not folder.is_dir() or folder.is_symlink():
        raise FileNotFoundError(f"Project folder '{folder}' not found.")
    real, real_root = folder.resolve(), root.resolve()
    if real_root not in real.parents:
        raise ValueError("The project folder is not inside the scanned folder.")
    for protected in (PROJECT_DIR.resolve(), get_root().resolve()):
        if real == protected or real in protected.parents:
            raise ValueError(f"'{folder}' contains {protected} — refusing to delete it.")
    for marker in ("data.yaml", "classes.txt", "notes.json"):
        found = next(iter(real.glob(f"*/{marker}")), None) or next(iter(real.glob(marker)), None)
        if found:
            raise ValueError(f"'{folder}' looks like it holds a dataset ({found.relative_to(real)}) — refusing to delete it.")
    return folder


def delete_folder(folder: Path) -> dict[str, Any]:
    files = sum(1 for p in folder.rglob("*") if p.is_file())
    shutil.rmtree(folder)
    logger.info("Deleted project folder %s (%d files)", folder, files)
    return {"deleted": str(folder), "files": files}
