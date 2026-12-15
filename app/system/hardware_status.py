"""GPU / memory / disk snapshot for the monitor.
"""


from __future__ import annotations

import os
import shutil
import subprocess

from pathlib import Path
from typing import Optional

from app.config import PROJECT_DIR
from app.datasets.dataset_root import get_root


def gpu_status() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue

        def num(v: str) -> Optional[float]:
            try:
                return float(v)
            except ValueError:
                return None

        gpus.append({
            "index": int(parts[0]), "name": parts[1], "util": num(parts[2]),
            "mem_used_mb": num(parts[3]), "mem_total_mb": num(parts[4]), "temp_c": num(parts[5]),
        })
    return gpus


def memory_info() -> dict:
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                info[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return {"total": info.get("MemTotal"), "available": info.get("MemAvailable")}


def system_status() -> dict:
    root = get_root()
    disk = shutil.disk_usage(root if root.exists() else PROJECT_DIR)
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    return {
        "gpus": gpu_status(),
        "cpu_count": os.cpu_count(),
        "load_avg": load,
        "memory": memory_info(),
        "disk": {"total": disk.total, "free": disk.free},
    }
