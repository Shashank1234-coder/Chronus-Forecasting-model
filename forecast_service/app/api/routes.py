"""HTTP endpoints.

API1  GET  /forecast            serve this week's forecast from BigQuery; if it is not there yet, start the job (API2)
API2  POST /forecast/run        start the batch in the background and return a job id at once (never blocks)
      GET  /jobs/{job_id}       job status
      POST /forecast/realtime   on-demand forecast for a few series, computed now, not stored
      GET  /health
Blocking work (BigQuery, the model) runs in worker threads so the event loop stays free.
"""
from __future__ import annotations

import asyncio
import json
from datetime import date, datetime
from typing import Literal, Optional

import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from app.pipeline.preprocess import monday_of
from app.pipeline.run import run_pipeline

router = APIRouter()
RETRY_AFTER_SECONDS = 60
VIEW_TABLE = {"weekly": "forecast_weekly", "summary": "forecast_summary", "metrics": "forecast_metrics"}


# ---- helpers ----------------------------------------------------------------------------------------------------------
def container(request: Request):
    return request.app.state.container


async def check_key(request: Request, x_api_key: Optional[str] = Header(default=None)) -> None:
    key = container(request).settings.api_key
    if key and x_api_key != key:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def records(df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    for c in df.columns:
        sample = df[c].dropna()
        if "date" in str(df[c].dtype).lower() or (len(sample) and isinstance(sample.iloc[0], (date, datetime))):
            df[c] = df[c].astype(str)
    return json.loads(df.to_json(orient="records"))


def started_body(job: dict, created: bool, run_week: date) -> dict:
    return {"status": "running", "run_week": run_week.isoformat(), "job_id": job["job_id"],
            "job_status": job["status"], "newly_started": created,
            "message": "The forecast for this week is being generated in the background and takes a couple of minutes. "
                       f"Call this endpoint again in about {RETRY_AFTER_SECONDS} seconds, or check GET /jobs/{job['job_id']}."}


# ---- API1 -------------------------------------------------------------------------------------------------------------
@router.get("/forecast", dependencies=[Depends(check_key)])
async def get_forecast(request: Request, response: Response,
                       customer_id: Optional[int] = None, family: Optional[str] = None,
                       phase: Literal["future", "holdout", "all"] = "future",
                       view: Literal["weekly", "summary", "metrics"] = "weekly",
                       as_of: Optional[date] = None, limit: int = Query(10000, ge=1, le=100000)):
    """Forecast for the week containing `as_of` (default today).

    * available in BigQuery -> 200 with the rows
    * not available        -> start the background job (API2) and answer 202; call again later to get the rows
    view=metrics returns the holdout WAPE / bias / accuracy table (customer and family filters do not apply to it).
    """
    c = container(request)
    day = as_of or date.today()
    run_week = monday_of(day).date()

    if await asyncio.to_thread(c.store.is_complete, run_week):
        df = await asyncio.to_thread(c.store.read, VIEW_TABLE[view], run_week, customer_id, family,
                                     None if phase == "all" else phase, limit)
        return {"status": "ready", "run_week": run_week.isoformat(), "view": view, "count": len(df), "data": records(df)}

    job, created = await asyncio.to_thread(c.jobs.submit, day)
    response.status_code = 202
    response.headers["Retry-After"] = str(RETRY_AFTER_SECONDS)
    return started_body(job, created, run_week)


# ---- API2 -------------------------------------------------------------------------------------------------------------
class RunRequest(BaseModel):
    as_of: Optional[date] = Field(None, description="Any date in the target week. Default: today.")
    force: bool = Field(False, description="Re-run even if this week's forecast already exists (replaces it).")


@router.post("/forecast/run", status_code=202, dependencies=[Depends(check_key)])
async def run_forecast(request: Request, response: Response, body: RunRequest = RunRequest()):
    """Customer x product-family forecast for the whole portfolio, as a background job. Returns at once with a job id."""
    c = container(request)
    day = body.as_of or date.today()
    run_week = monday_of(day).date()
    if not body.force and await asyncio.to_thread(c.store.is_complete, run_week):
        response.status_code = 200
        return {"status": "ready", "run_week": run_week.isoformat(),
                "message": "Forecast for this week already exists. Use GET /forecast, or pass force=true to re-run."}
    job, created = await asyncio.to_thread(c.jobs.submit, day)
    response.headers["Retry-After"] = str(RETRY_AFTER_SECONDS)
    return started_body(job, created, run_week)


@router.get("/jobs/{job_id}", dependencies=[Depends(check_key)])
async def job_status(request: Request, job_id: str):
    job = await asyncio.to_thread(container(request).jobs.get, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job_id")
    return job


# ---- realtime ---------------------------------------------------------------------------------------------------------
class RealtimeRequest(BaseModel):
    customer_id: int
    family: Optional[str] = Field(None, description="One product family; omit for all families of the customer.")
    as_of: Optional[date] = None


@router.post("/forecast/realtime", dependencies=[Depends(check_key)])
async def realtime(request: Request, body: RealtimeRequest):
    """Compute now, for one customer (optionally one family). Nothing is written to BigQuery."""
    c = container(request)
    day = body.as_of or date.today()
    result = await asyncio.to_thread(
        run_pipeline, c.settings, c.source, c.forecaster, day, [body.customer_id],
        [body.family] if body.family else None)
    n = result.meta["n_series_future"]
    if n == 0:
        raise HTTPException(status_code=404, detail="no eligible series for this customer / family")
    if n > c.settings.max_realtime_series:
        raise HTTPException(status_code=400, detail=f"{n} series; realtime is limited to {c.settings.max_realtime_series}. Use the batch.")
    return {"status": "ready", "realtime": True, "run_week": result.run_week.isoformat(),
            "weekly": records(result.weekly), "summary": records(result.summary), "metrics": records(result.metrics),
            "skipped": records(result.skipped)}


@router.get("/health")
async def health(request: Request):
    return {"status": "ok"}
