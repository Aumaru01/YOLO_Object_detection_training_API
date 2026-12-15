"""Single-worker job queue: a dispatcher thread runs each job in its own subprocess.
"""


import atexit
import json
import logging
import multiprocessing
import queue as queue_mod
import threading

from datetime import datetime
from typing import Any, Optional

from app.config import JOBS_LOG_DIR
from app.jobs.job_record import JobRecord
from app.jobs.worker import worker_entrypoint

logger = logging.getLogger("queue_worker_log")


# "spawn" avoids inheriting locks/threads from the API process (which runs a
# background dispatcher thread) — safer than "fork" in a multi-threaded app.
_MP_CTX = multiprocessing.get_context("spawn")


class JobQueue:
    """Single-worker in-process job queue — no Redis, no separate worker service.

    A background dispatcher thread runs jobs one at a time, each inside its
    own worker subprocess so a running job can be canceled via terminate().
    """

    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._pending: "queue_mod.Queue[str]" = queue_mod.Queue()
        self._lock = threading.Lock()
        self._load_history()
        self._dispatcher = threading.Thread(target=self._dispatch_loop, daemon=True)
        self._dispatcher.start()
        atexit.register(self._terminate_all)

    def _load_history(self) -> None:
        """Reload job records persisted by earlier API runs (read-only history).
        Jobs that were still queued/running when the API stopped are marked failed.
        """
        for meta in sorted(JOBS_LOG_DIR.glob("*/job.json")):
            try:
                record = JobRecord.from_json(json.loads(meta.read_text(encoding="utf-8")))
            except Exception:
                logger.warning("Skipping unreadable job record %s", meta)
                continue
            if record.status in ("queued", "started"):
                record.status = "failed"
                record.error = "Interrupted: the API was restarted while this job was queued or running."
                record.ended_at = record.ended_at or datetime.utcnow()
                record.save()
            self._jobs[record.job_id] = record
        if self._jobs:
            logger.info("Loaded %d job record(s) from %s", len(self._jobs), JOBS_LOG_DIR)

    def _terminate_all(self) -> None:
        """Terminate any still-running worker process on API shutdown.

        Worker processes are non-daemonic (see _dispatch_loop) — required so
        ultralytics/torch can spawn their own DataLoader worker children,
        since Python forbids daemonic processes from having children — so
        this is the substitute safety net against leaving them orphaned.
        """
        with self._lock:
            processes = [r.process for r in self._jobs.values() if r.process is not None]
        for process in processes:
            if process.is_alive():
                process.terminate()

    def enqueue(
        self,
        job_id: str,
        job_name: str,
        training: dict[str, Any],
        roboflow: Optional[dict[str, Any]] = None,
        dataset_path: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> JobRecord:
        record = JobRecord(
            job_id=job_id, job_name=job_name, training=training,
            roboflow=roboflow, dataset_path=dataset_path, output_path=output_path,
        )
        with self._lock:
            self._jobs[job_id] = record
        record.save()
        self._pending.put(job_id)
        return record

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def all_jobs(self) -> list[JobRecord]:
        with self._lock:
            return list(self._jobs.values())

    def position(self, job_id: str) -> Optional[int]:
        """1-based position in the pending queue, or None if not queued."""
        pending_ids = list(self._pending.queue)
        if job_id in pending_ids:
            return pending_ids.index(job_id) + 1
        return None

    def pending_count(self) -> int:
        return self._pending.qsize()

    def cancel(self, job_id: str) -> str:
        """Cancel a queued or running job. Returns the resulting status.

        Raises KeyError if the job is unknown.
        """
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(job_id)
            if record.status not in ("queued", "started"):
                return record.status
            process = record.process
            record.status = "canceled"
            record.ended_at = datetime.utcnow()
            record.save()
        if process is not None:
            process.terminate()
        return "canceled"

    def remove(self, job_id: str) -> Optional[JobRecord]:
        """Forget a job that is no longer queued or running (its files are the caller's)."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None or record.status in ("queued", "started") or record.process is not None:
                return None
            return self._jobs.pop(job_id)

    def _dispatch_loop(self) -> None:
        while True:
            job_id = self._pending.get()
            with self._lock:
                record = self._jobs.get(job_id)
                if record is None or record.status == "canceled":
                    continue
                result_queue = _MP_CTX.Queue()
                # Not daemonic: ultralytics/torch spawn their own DataLoader
                # worker child processes, which Python forbids for daemonic
                # processes (see JobQueue._terminate_all for the tradeoff).
                process = _MP_CTX.Process(
                    target=worker_entrypoint,
                    args=(
                        record.roboflow, record.training, record.job_name,
                        record.dataset_path, record.output_path, result_queue,
                        record.job_id,
                    ),
                )
                record.process = process
                record.status = "started"
                record.started_at = datetime.utcnow()

            process.start()
            with self._lock:
                record.pid = process.pid
                record.save()
            process.join()

            with self._lock:
                record.exitcode = process.exitcode
                if record.status == "canceled":
                    record.process = None
                    record.save()
                    continue
                if not result_queue.empty():
                    kind, payload = result_queue.get()
                    if kind == "ok":
                        record.result = payload
                        record.status = "finished"
                    else:
                        record.error = payload
                        record.status = "failed"
                else:
                    record.status = "failed"
                    record.error = (
                        f"Worker process exited unexpectedly (code={process.exitcode})."
                    )
                record.ended_at = datetime.utcnow()
                record.process = None
                record.save()
