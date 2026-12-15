"""Training progress snapshots (progress.json), read by the UI's training monitor.
"""


from __future__ import annotations

import json
import logging
import os
import time

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from ultralytics import YOLO

logger = logging.getLogger("backend_log")


def _to_float(value: Any) -> Optional[float]:
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


class ProgressReporter:
    """Writes a small JSON snapshot of training progress to ``path``.

    Hooked into ultralytics via trainer callbacks; the API process reads the
    file to drive the UI's training monitor. Writes are atomic (tmp + rename)
    and batch-level updates are throttled.
    """

    BATCH_WRITE_INTERVAL = 1.0  # seconds

    def __init__(self, path: Optional[str | Path]) -> None:
        self.path = Path(path) if path else None
        self.state: dict[str, Any] = {
            "stage": "starting", "stage_detail": "", "epoch": 0, "epochs": None,
            "batch": 0, "batches": None, "losses": {}, "history": [],
            "best_fitness": None, "save_dir": None, "train_started_at": None,
            "eval": {}, "updated_at": time.time(),
        }
        self._last_write = 0.0
        self._in_epoch = False
        self.write(force=True)

    def write(self, force: bool = False) -> None:
        if self.path is None:
            return
        now = time.time()
        if not force and now - self._last_write < self.BATCH_WRITE_INTERVAL:
            return
        self._last_write = now
        self.state["updated_at"] = now
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as exc:  # never let monitoring break training
            logger.debug("Progress write failed: %s", exc)

    def stage(self, stage: str, detail: str = "", **extra: Any) -> None:
        self.state.update(stage=stage, stage_detail=detail, **extra)
        self.write(force=True)

    # -- ultralytics callbacks ------------------------------------------
    def attach(self, model: "YOLO") -> None:
        model.add_callback("on_pretrain_routine_start", self._on_pretrain_start)
        model.add_callback("on_train_start", self._on_train_start)
        model.add_callback("on_train_epoch_start", self._on_epoch_start)
        model.add_callback("on_train_batch_end", self._on_batch_end)
        model.add_callback("on_train_epoch_end", self._on_epoch_end)
        model.add_callback("on_fit_epoch_end", self._on_fit_epoch_end)
        model.add_callback("on_train_end", self._on_train_end)

    def _losses(self, trainer: Any) -> dict[str, float]:
        if getattr(trainer, "tloss", None) is None:
            return {}
        try:
            items = trainer.label_loss_items(trainer.tloss, prefix="train")
        except Exception:
            return {}
        return {k: v for k, v in ((k, _to_float(v)) for k, v in items.items()) if v is not None}

    def _on_pretrain_start(self, trainer: Any) -> None:
        self.stage("preparing", "Building dataloaders and model")

    def _on_train_start(self, trainer: Any) -> None:
        try:
            batches = len(trainer.train_loader)
        except Exception:
            batches = None
        self.state.update(
            epochs=trainer.epochs, batches=batches, save_dir=str(trainer.save_dir),
            train_started_at=time.time(),
        )
        self.stage("training", "")

    def _on_epoch_start(self, trainer: Any) -> None:
        self._in_epoch = True
        self.state.update(epoch=trainer.epoch + 1, batch=0, epoch_started_at=time.time())
        self.stage("training", f"Epoch {trainer.epoch + 1}/{trainer.epochs}")

    def _on_batch_end(self, trainer: Any) -> None:
        self.state["batch"] += 1
        self.state["losses"] = self._losses(trainer)
        self.write()

    def _on_epoch_end(self, trainer: Any) -> None:
        self.state["losses"] = self._losses(trainer)
        self.stage("validating", f"Validating epoch {trainer.epoch + 1}/{trainer.epochs}")

    def _on_fit_epoch_end(self, trainer: Any) -> None:
        # ultralytics also fires this after training, for its final validation
        # of best.pt (logged at epoch+1) — keep that out of the per-epoch history.
        final = not self._in_epoch
        self._in_epoch = False
        entry: dict[str, Any] = {"epoch": trainer.epoch + 1, "time": time.time()}
        entry.update(self._losses(trainer))
        for k, v in (trainer.metrics or {}).items():
            fv = _to_float(v)
            if fv is not None:
                entry[k] = fv
        for k, v in (getattr(trainer, "lr", None) or {}).items():
            fv = _to_float(v)
            if fv is not None:
                entry[k] = fv
        if final:
            self.state["final_val"] = entry
            self.write(force=True)
            return
        fitness = _to_float(getattr(trainer, "fitness", None))
        best = _to_float(getattr(trainer, "best_fitness", None))
        if fitness is not None:
            entry["fitness"] = fitness
        self.state["history"].append(entry)
        self.state["best_fitness"] = best
        # ultralytics saves best.pt on the epoch whose fitness equals best_fitness
        # (fitness = mAP50-95 for detection).
        if fitness is not None and best is not None and fitness == best:
            self.state["best_epoch"] = entry["epoch"]
        self.stage("training", f"Epoch {trainer.epoch + 1}/{trainer.epochs} done")

    def _on_train_end(self, trainer: Any) -> None:
        self.stage("trained", "Training finished — running final evaluation")
