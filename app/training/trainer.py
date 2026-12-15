"""YOLO fine-tuning backend: Roboflow download -> train -> evaluate.
Every parameter comes from the caller (API -> job worker -> here).
"""


from __future__ import annotations

import logging
import shutil

from pathlib import Path
from typing import Any, Optional

import yaml

from roboflow import Roboflow
from ultralytics import YOLO

from app.config import DATASET_DIR, MODEL_DIR
from app.datasets.yolo_format import locate_data_yaml
from app.training.device import validate_device
from app.training.progress_reporter import ProgressReporter

logger = logging.getLogger("backend_log")


class YOLOTrainBackend:
    """Training backend — every parameter comes from the caller (API -> worker -> here)."""

    def __init__(
        self,
        model: str,
        job_name: str,
        api_key: Optional[str] = None,
        workspace: Optional[str] = None,
        project_name: Optional[str] = None,
        version: Optional[int] = None,
        dataset_format: Optional[str] = None,
        dataset_path: Optional[str | Path] = None,
        output_path: Optional[str | Path] = None,
        progress_file: Optional[str | Path] = None,
    ) -> None:
        self.progress = ProgressReporter(progress_file)

        # Roboflow — omitted when training on an already-local dataset.
        self.rf = Roboflow(api_key=api_key) if api_key else None
        self.workspace = workspace
        self.project_name = project_name
        self.version = version
        self.dataset_format = dataset_format

        # Model
        self.model_name = model
        self._model: Optional[YOLO] = None

        # dataset_path/output_path override the default dataset/{job_name}/
        # and models/{job_name}/ conventions, letting a job read/write at
        # arbitrary filesystem paths. output_path still gets a job_name
        # subfolder, so multiple jobs sharing one output_path don't collide.
        self.job_name = job_name
        self.dataset_dir = Path(dataset_path) if dataset_path else (DATASET_DIR / job_name)
        self.model_dir = Path(output_path, job_name) if output_path else (MODEL_DIR / job_name)
        self._data_yaml_cache: Optional[Path] = None

        # Only create model dir upfront — Roboflow skips download if
        # dataset_dir already exists, so it must not be pre-created.
        self.model_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Backend ready — %s", self)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def model(self) -> YOLO:
        if self._model is None:
            logger.info("Loading model '%s' ...", self.model_name)
            self._model = YOLO(self.model_name)
        return self._model

    def _find_data_yaml(self) -> Optional[Path]:
        if self._data_yaml_cache and self._data_yaml_cache.exists():
            return self._data_yaml_cache

        found = locate_data_yaml(self.dataset_dir)
        if found:
            self._data_yaml_cache = found
            logger.info("Found data.yaml at: %s", found)
        return found

    @property
    def data_yaml_path(self) -> Path:
        """Return data.yaml path, or expected path if not yet downloaded."""
        found = self._find_data_yaml()
        return found if found else self.dataset_dir / "data.yaml"


    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    def download_dataset(self, *, force: bool = False) -> Path:
        """Download dataset from Roboflow."""
        if self._find_data_yaml() and not force:
            logger.info("Dataset already at '%s' — skipping.", self.data_yaml_path)
            return self.dataset_dir

        if self.rf is None:
            raise RuntimeError(
                f"No local dataset found at '{self.dataset_dir}' and no Roboflow "
                "credentials were provided to download one."
            )

        self.progress.stage("downloading", f"{self.workspace}/{self.project_name} v{self.version}")
        logger.info(
            "Downloading: %s/%s v%d (%s) ...",
            self.workspace, self.project_name, self.version, self.dataset_format,
        )
        project = self.rf.workspace(self.workspace).project(self.project_name)
        project.version(self.version).download(
            self.dataset_format, location=str(self.dataset_dir),
        )

        all_files = list(self.dataset_dir.rglob("*")) if self.dataset_dir.exists() else []
        logger.info("Downloaded %d files to '%s'.", len(all_files), self.dataset_dir)
        yaml_files = [f for f in all_files if f.name == "data.yaml"]
        if yaml_files:
            logger.info("Found data.yaml at: %s", yaml_files[0])
            self._data_yaml_cache = yaml_files[0]
        else:
            logger.error("data.yaml NOT FOUND after download! Files in dir:")
            for f in sorted(all_files)[:20]:
                logger.error("  %s", f)

        return self.dataset_dir

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, train_params: dict[str, Any]) -> dict[str, Any]:
        """Run training with the given hyperparameters."""
        if not self.data_yaml_path.exists():
            logger.info("Dataset not found — downloading first.")
            self.download_dataset()

        device = validate_device(train_params["device"])

        train_args: dict[str, Any] = {
            "data": str(self.data_yaml_path),
            "epochs": train_params["epochs"],
            "imgsz": train_params["img_size"],
            "batch": train_params["batch_size"],
            "patience": train_params["patience"],
            "optimizer": train_params["optimizer"],
            "lr0": train_params["lr0"],
            "scale": train_params["scale"],
            "mosaic": train_params["mosaic"],
            "mixup": train_params["mixup"],
            "copy_paste": train_params["copy_paste"],
            # Colour / flip augmentation (.get: jobs queued before these existed)
            "hsv_h": train_params.get("hsv_h", 0.015),
            "hsv_s": train_params.get("hsv_s", 0.7),
            "hsv_v": train_params.get("hsv_v", 0.4),
            "fliplr": train_params.get("fliplr", 0.5),
            "plots": train_params["plots"],
            "cache": train_params["cache"],
            "device": device,
            "project": str(self.model_dir),
            "save": True,
        }

        logger.info(
            "Training — epochs=%s, batch=%s, lr0=%s, device=%s, hsv=(%s, %s, %s), fliplr=%s, save='%s'",
            train_args["epochs"], train_args["batch"], train_args["lr0"], device,
            train_args["hsv_h"], train_args["hsv_s"], train_args["hsv_v"], train_args["fliplr"],
            self.model_dir,
        )

        self.progress.stage("loading", f"Loading model {self.model_name}")
        self.progress.attach(self.model)
        self.model.train(**train_args)
        best_epoch = self.progress.state.get("best_epoch")
        logger.info("Training complete. best.pt = epoch %s of %s.", best_epoch, len(self.progress.state["history"]))
        weights = self._copy_best_weights()

        return {
            "best_epoch": best_epoch,
            "epochs_run": len(self.progress.state["history"]),
            "job_name": self.job_name,
            "model_dir": str(self.model_dir),
            "weights": str(weights) if weights else None,
            "dataset_dir": str(self.dataset_dir),
            "epochs": train_args["epochs"],
            "device": device,
        }

    def _copy_best_weights(self) -> Optional[Path]:
        """Copy this run's best.pt to model_dir/{job_name}.pt (the project's model file)."""
        trainer = getattr(self.model, "trainer", None)
        best = Path(getattr(trainer, "best", "") or "")
        if not best.is_file():
            logger.warning("best.pt not found after training (%s) — no %s.pt copy made.", best, self.job_name)
            return None
        target = self.model_dir / f"{self.job_name}.pt"
        shutil.copy2(best, target)
        logger.info("Copied %s -> %s", best, target)
        return target

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(self, train_params: dict[str, Any]) -> dict[str, float]:
        """Run validation (plus a test-set pass, if the dataset defines one)
        and return mAP metrics. Results are saved under model_dir/val/ (and
        model_dir/test/, if applicable), alongside the trained weights.
        """
        if not self.data_yaml_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at '{self.data_yaml_path}'. "
                "Call download_dataset() first."
            )

        device = validate_device(train_params["device"])

        logger.info("Running evaluation ...")
        self.progress.stage("evaluating", "Validation split")
        metrics = self.model.val(
            data=str(self.data_yaml_path),
            imgsz=train_params["img_size"],
            device=device,
            plots=True,
            project=str(self.model_dir),
            name="val",
        )
        result = {
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
        }
        logger.info("mAP50: %.4f | mAP50-95: %.4f", result["mAP50"], result["mAP50_95"])

        with open(self.data_yaml_path, "r", encoding="utf-8") as f:
            has_test_split = bool((yaml.safe_load(f) or {}).get("test"))

        if has_test_split:
            logger.info("Running test-set evaluation ...")
            self.progress.stage("evaluating", "Test split")
            test_metrics = self.model.val(
                data=str(self.data_yaml_path),
                split="test",
                imgsz=train_params["img_size"],
                device=device,
                plots=True,
                project=str(self.model_dir),
                name="test",
            )
            result["test_mAP50"] = float(test_metrics.box.map50)
            result["test_mAP50_95"] = float(test_metrics.box.map)
            logger.info(
                "test mAP50: %.4f | test mAP50-95: %.4f",
                result["test_mAP50"], result["test_mAP50_95"],
            )

        self.progress.state["eval"] = result
        return result

    # ------------------------------------------------------------------
    # Full pipeline (download -> train -> evaluate)
    # ------------------------------------------------------------------
    def run_pipeline_roboflow(self, train_params: dict[str, Any]) -> dict[str, Any]:
        """Execute the full pipeline: download from Roboflow -> train -> evaluate."""
        logger.info("=== Starting full pipeline [%s] ===", self.job_name)

        self.download_dataset()
        train_result = self.train(train_params)
        eval_result = self.evaluate(train_params)

        result = {**train_result, **eval_result}
        logger.info("=== Pipeline complete [%s] === Result: %s", self.job_name, result)
        self.progress.stage("finished", "Pipeline complete", result=result)
        return result

    def run_pipeline_local(self, train_params: dict[str, Any]) -> dict[str, Any]:
        """Execute the pipeline on an already-present local dataset: train -> evaluate."""
        logger.info("=== Starting local pipeline [%s] ===", self.job_name)

        if not self.data_yaml_path.exists():
            raise FileNotFoundError(
                f"No local dataset found at '{self.dataset_dir}'. Place a dataset "
                "(with data.yaml) there before submitting a local training job."
            )

        train_result = self.train(train_params)
        eval_result = self.evaluate(train_params)

        result = {**train_result, **eval_result}
        logger.info("=== Local pipeline complete [%s] === Result: %s", self.job_name, result)
        self.progress.stage("finished", "Pipeline complete", result=result)
        return result

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def cleanup_dataset(self) -> None:
        """Delete dataset_dir. Unused today — dangerous for in-place (non-copied) datasets."""
        if self.dataset_dir.exists():
            shutil.rmtree(self.dataset_dir)
            logger.info("Cleaned up '%s'.", self.dataset_dir)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"YOLOTrainBackend(job={self.job_name!r}, "
            f"project={self.project_name!r}, "
            f"v{self.version}, model={self.model_name!r})"
        )
