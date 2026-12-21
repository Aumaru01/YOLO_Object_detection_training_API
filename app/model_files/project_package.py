"""Download package of a trained project: one zip with

    <project>/metrics results/   results.png, confusion matrices, P / R / PR / F1 curves
    <project>/<project>.onnx     best.onnx, renamed
    <project>/class_mapping.txt  {'0': 'name', ...}, one class per line
"""


from __future__ import annotations

import logging
import os
import tempfile
import zipfile

from pathlib import Path
from typing import Any, Optional

from app.model_export.checkpoint_metadata import checkpoint_metadata

logger = logging.getLogger("api_log")

METRICS_FOLDER = "metrics results"
METRIC_FILES = (
    "results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
    "BoxR_curve.png", "BoxPR_curve.png", "BoxP_curve.png", "BoxF1_curve.png",
)


def package_folder(root: Path, project: str) -> Path:
    """The project folder as listed by the scan: root/project, or root itself for files directly in it."""
    project = (project or "").strip().strip("/")
    if not project or "\\" in project or any(p in ("", ".", "..") for p in project.split("/")):
        raise ValueError("Invalid project name.")
    folder = root / project
    if not folder.is_dir() and project == root.name:
        folder = root
    if not folder.is_dir():
        raise FileNotFoundError(f"Project folder '{folder}' not found.")
    real, real_root = folder.resolve(), root.resolve()
    if real != real_root and real_root not in real.parents:
        raise ValueError("The project folder is not inside the scanned folder.")
    return folder


def _newest(paths: list[Path]) -> Optional[Path]:
    paths = [p for p in paths if p.is_file()]
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def source_weights(folder: Path) -> Path:
    """The newest best.pt in the project, else <project>.pt."""
    pt = _newest(list(folder.rglob("best.pt"))) or _newest(list(folder.rglob(f"{folder.name}.pt")))
    if pt is None:
        raise FileNotFoundError(f"No best.pt (or {folder.name}.pt) in '{folder}'.")
    return pt


def _metric_files(folder: Path, pt: Path) -> dict[str, Path]:
    """Each metric image: from the final evaluation (val/) first, else the training run folder."""
    run_dir = pt.parent.parent if pt.parent.name == "weights" else pt.parent
    found: dict[str, Path] = {}
    for name in METRIC_FILES:
        for d in (folder / "val", run_dir, folder):
            if (d / name).is_file():
                found[name] = d / name
                break
        else:
            hit = _newest(list(folder.rglob(name)))
            if hit:
                found[name] = hit
    return found


def check(folder: Path) -> dict[str, Any]:
    """What the package will contain, and whether best.onnx must be (re)made first."""
    pt = source_weights(folder)
    onnx = pt.with_suffix(".onnx")
    metrics = _metric_files(folder, pt)
    return {
        "project": folder.name,
        "folder": str(folder),
        "source_pt": str(pt),
        "onnx": str(onnx),
        "onnx_exists": onnx.is_file(),
        "onnx_stale": onnx.is_file() and onnx.stat().st_mtime < pt.stat().st_mtime,
        "metrics": sorted(metrics),
        "metrics_missing": [n for n in METRIC_FILES if n not in metrics],
    }


def class_mapping(pt: Path) -> dict[str, str]:
    meta = checkpoint_metadata(pt)
    names = meta.get("class_names")
    if not names:
        raise ValueError(meta.get("error") or f"No class names in '{pt.name}'.")
    return {str(i): n for i, n in enumerate(names)}


def mapping_text(mapping: dict[str, str]) -> str:
    """One class per line, still a valid Python dict:
    {
        '0': 'Amazon_logo',
        '1': 'blue_card',
    }
    """
    lines = [f"    {k!r}: {v!r}," for k, v in mapping.items()]
    return "{\n" + "\n".join(lines) + "\n}\n"


def build_zip(folder: Path) -> Path:
    """Write the package to a temp file (the caller deletes it after sending)."""
    info = check(folder)
    if not info["onnx_exists"]:
        raise FileNotFoundError(f"No {Path(info['onnx']).name} next to {info['source_pt']} — convert it to ONNX first.")
    name = folder.name
    mapping = class_mapping(Path(info["source_pt"]))
    metrics = _metric_files(folder, Path(info["source_pt"]))
    fd, tmp = tempfile.mkstemp(prefix=f"{name}_", suffix=".zip")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname, path in metrics.items():
                zf.write(path, f"{name}/{METRICS_FOLDER}/{fname}")
            zf.write(info["onnx"], f"{name}/{name}.onnx", compress_type=zipfile.ZIP_STORED)
            zf.writestr(f"{name}/class_mapping.txt", mapping_text(mapping))
    except BaseException:
        os.unlink(tmp)
        raise
    logger.info("Packaged project %s: %d metric images, %s, %d classes", folder, len(metrics), info["onnx"], len(mapping))
    return Path(tmp)
