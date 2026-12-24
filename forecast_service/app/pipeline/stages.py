"""The three backtest stages. Each reads its input from `base_uri` and writes its output there, so a stage can be
re-run alone and every model can reuse the same ingested and prepared data.

  ingest        BigQuery -> weekly.parquet, calendar.parquet, items.parquet, ingest.json
  preprocess    those files -> series.parquet (dense weekly series per customer x family), calendar_weekly.parquet
  fit-evaluate  series + calendar -> forecast the holdout, score it, (caller stores results and logs to MLflow)
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from app.config import Settings
from app.data.source import DataSource
from app.pipeline.artifacts import join, read_json, read_parquet, write_json, write_parquet
from app.pipeline.backtest import evaluate_holdout
from app.pipeline.features import calendar_weekly
from app.pipeline.model import Forecaster
from app.pipeline.preprocess import build_family_series, last_complete_week, monday_of

KEY = ["tenant_id", "customer_id", "family"]


def ingest(cfg: Settings, source: DataSource, as_of: date, base_uri: str) -> dict:
    end = last_complete_week(as_of)
    weekly, calendar, items = source.load(end)
    write_parquet(weekly, join(base_uri, "weekly.parquet"))
    write_parquet(calendar, join(base_uri, "calendar.parquet"))
    write_parquet(items, join(base_uri, "items.parquet"))
    meta = dict(stage="ingest", as_of=str(as_of), run_week=monday_of(as_of).date().isoformat(),
                last_complete_week=end.date().isoformat(), rows_weekly=len(weekly), rows_calendar=len(calendar),
                rows_items=len(items), latest_week=None if weekly.empty else str(pd.to_datetime(weekly["week_start"]).max().date()))
    write_json(meta, join(base_uri, "ingest.json"))
    return meta


def preprocess(cfg: Settings, as_of: date, base_uri: str) -> dict:
    end = last_complete_week(as_of)
    weekly = read_parquet(join(base_uri, "weekly.parquet"))
    calendar = read_parquet(join(base_uri, "calendar.parquet"))
    items = read_parquet(join(base_uri, "items.parquet"))
    series, dropped = build_family_series(weekly, items, end)
    frames = [pd.DataFrame({"tenant_id": k[0], "customer_id": k[1], "family": k[2],
                            "week_start": s.index, "qty": s.values}) for k, s in series.items()]
    long = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=KEY + ["week_start", "qty"])
    write_parquet(long, join(base_uri, "series.parquet"))
    cal_frames = [df.reset_index().assign(tenant_id=t) for t, df in calendar_weekly(calendar).items()]
    write_parquet(pd.concat(cal_frames, ignore_index=True), join(base_uri, "calendar_weekly.parquet"))
    meta = dict(stage="preprocess", n_series=len(series), rows_without_family=dropped, last_complete_week=end.date().isoformat())
    write_json(meta, join(base_uri, "preprocess.json"))
    return meta


def load_prepared(base_uri: str) -> tuple[dict, dict]:
    long = read_parquet(join(base_uri, "series.parquet"))
    series = {}
    for key, g in long.groupby(KEY):
        series[key] = g.set_index("week_start")["qty"].sort_index().astype(float)
    cal_long = read_parquet(join(base_uri, "calendar_weekly.parquet"))
    cal = {int(t): g.drop(columns="tenant_id").set_index("week_start").sort_index() for t, g in cal_long.groupby("tenant_id")}
    return series, cal


def fit_evaluate(cfg: Settings, forecaster: Forecaster, as_of: date, base_uri: str):
    series, cal = load_prepared(base_uri)
    scores, stored = evaluate_holdout(cfg, series, cal, forecaster, as_of)
    stored.meta["snapshot"] = base_uri
    stored.meta["ingest"] = read_json(join(base_uri, "ingest.json"))
    return scores, stored
