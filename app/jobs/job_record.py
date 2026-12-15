"""A submitted job's record, persisted to logs/jobs/{job_id}/job.json.
"""


import json
import logging
import os

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from app.jobs.job_files import job_dir

logger = logging.getLogger("queue_worker_log")


@dataclass
class JobRecord:
    """In-memory record of a submitted job."""
    job_id: str
    job_name: str
    training: dict[str, Any]
    roboflow: Optional[dict[str, Any]] = None
    dataset_path: Optional[str] = None
    output_path: Optional[str] = None
    status: str = "queued"
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    pid: Optional[int] = None
    exitcode: Optional[int] = None
    process: Optional[Any] = field(default=None, repr=False)

    _PERSISTED = (
        "job_id", "job_name", "training", "dataset_path", "output_path", "status",
        "result", "error", "pid", "exitcode",
    )

    def to_json(self) -> dict[str, Any]:
        data = {k: getattr(self, k) for k in self._PERSISTED}
        for k in ("created_at", "started_at", "ended_at"):
            v = getattr(self, k)
            data[k] = v.isoformat() if v else None
        data["source"] = "roboflow" if self.roboflow else "local"
        if self.roboflow:  # never write the API key to disk
            data["roboflow"] = {k: v for k, v in self.roboflow.items() if k != "api_key"}
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "JobRecord":
        kwargs = {k: data.get(k) for k in cls._PERSISTED if k in data}
        for k in ("created_at", "started_at", "ended_at"):
            if data.get(k):
                kwargs[k] = datetime.fromisoformat(data[k])
        kwargs.setdefault("training", {})
        record = cls(**kwargs)
        record.roboflow = data.get("roboflow")
        return record

    def save(self) -> None:
        try:
            job_dir(self.job_id).mkdir(parents=True, exist_ok=True)
            path = job_dir(self.job_id) / "job.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.to_json(), indent=2, default=str), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            logger.exception("Could not persist job record %s", self.job_id)
