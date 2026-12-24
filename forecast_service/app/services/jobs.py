"""Background job runner (API2's engine).

* One worker thread: forecasting is CPU / memory heavy, jobs run one at a time and queue behind each other.
* submit() returns immediately with a job id; the batch runs in the background.
* Status lives in memory (this process) and in the forecast_jobs event table (survives restarts, visible to other
  instances). A RUNNING job older than stale_job_minutes is treated as dead and does not block a new one.
* Run uvicorn with ONE worker process (the model is held in memory); concurrency comes from the job thread.
"""
from __future__ import annotations

import logging
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from app.config import Settings
from app.data.source import DataSource
from app.data.store import Store, new_job_id
from app.pipeline.model import Forecaster
from app.pipeline.preprocess import monday_of
from app.pipeline.run import run_pipeline

log = logging.getLogger("forecast.jobs")
ACTIVE = {"QUEUED", "RUNNING"}


def _utc() -> datetime:
    return datetime.now(timezone.utc)


class JobManager:
    def __init__(self, cfg: Settings, store: Store, source: DataSource, forecaster: Forecaster):
        self.cfg, self.store, self.source, self.forecaster = cfg, store, source, forecaster
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="forecast-job")
        self._jobs: dict[str, dict] = {}
        self._mu = threading.Lock()

    # ---- status ---------------------------------------------------------------------------------------------------
    def _from_store(self, row: dict | None) -> dict | None:
        if row is None:
            return None
        rw = row["run_week"]
        return dict(job_id=row["job_id"], run_week=rw if isinstance(rw, str) else rw.isoformat(), status=row["status"],
                    message=row.get("message") or "", updated_at=str(row["ts"]))

    def get(self, job_id: str) -> dict | None:
        with self._mu:
            if job_id in self._jobs:
                return dict(self._jobs[job_id])
        return self._from_store(self.store.get_job(job_id))

    def active(self, run_week: date) -> dict | None:
        """The queued / running job for this run_week, if any (this process first, then the shared event log)."""
        with self._mu:
            for j in self._jobs.values():
                if j["run_week"] == run_week.isoformat() and j["status"] in ACTIVE:
                    return dict(j)
        row = self.store.latest_job(run_week)
        if row and row["status"] in ACTIVE:
            age = _utc() - pd.Timestamp(row["ts"]).to_pydatetime().astimezone(timezone.utc)
            if age < timedelta(minutes=self.cfg.stale_job_minutes):
                return self._from_store(row)
        return None

    # ---- submit ---------------------------------------------------------------------------------------------------
    def submit(self, as_of: date) -> tuple[dict, bool]:
        """Queue a full batch for the week of `as_of`. Returns (job, created); an existing active job is reused."""
        run_week = monday_of(as_of).date()
        existing = self.active(run_week)
        if existing:
            return existing, False
        job = dict(job_id=new_job_id(), run_week=run_week.isoformat(), status="QUEUED", message="queued",
                   submitted_at=_utc().isoformat(), updated_at=_utc().isoformat())
        with self._mu:
            self._jobs[job["job_id"]] = job
        self._event(job, "QUEUED")
        self._pool.submit(self._run, job["job_id"], as_of)
        return dict(job), True

    def _event(self, job: dict, status: str, message: str = "") -> None:
        try:                                                                  # durable record first, so a reader that sees the
            self.store.log_job(job["job_id"], date.fromisoformat(job["run_week"]), status, message)   # new status finds it in the store too
        except Exception:                                                     # never let logging kill the job
            log.exception("could not write job event")
        with self._mu:
            job.update(status=status, message=message or job.get("message", ""), updated_at=_utc().isoformat())

    def _run(self, job_id: str, as_of: date) -> None:
        job = self._jobs[job_id]
        try:
            self._event(job, "RUNNING", "started")
            result = run_pipeline(self.cfg, self.source, self.forecaster, as_of,
                                  progress=lambda m: self._event_progress(job, m))
            self.store.write_run(monday_of(as_of).date(), result)
            self._event(job, "SUCCEEDED", f"{result.meta['n_series_future']} series forecast, {result.meta['n_skipped']} skipped")
        except Exception as exc:
            log.exception("job %s failed", job_id)
            self._event(job, "FAILED", f"{exc}\n{traceback.format_exc()[-1500:]}")

    def _event_progress(self, job: dict, msg: str) -> None:
        log.info("[job %s] %s", job["job_id"], msg)
        with self._mu:
            job["message"] = msg                                              # memory only; keeps the event table small
            job["updated_at"] = _utc().isoformat()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
