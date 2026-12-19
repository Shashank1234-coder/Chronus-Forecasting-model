"""The whole batch in one function: load -> preprocess -> features -> Chronos-3 -> holdout metrics -> future forecast.

Two phases use exactly the same code:
  holdout : model sees data up to (end - holdout_weeks); the last `holdout_weeks` are compared with the forecast
  future  : model sees data up to `end` (the last complete week); forecasts the next `horizon_weeks`
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from app.config import Settings
from app.data.source import DataSource
from app.pipeline.features import calendar_covers, calendar_weekly, covariates
from app.pipeline.metrics import compute_metrics
from app.pipeline.model import Forecaster
from app.pipeline.preprocess import W, build_family_series, eligibility, last_complete_week, monday_of
from app.pipeline.shape import final_forecast, pattern_share

log = logging.getLogger("forecast.run")

WEEKLY_COLS = ["run_week", "tenant_id", "customer_id", "family", "phase", "week_start", "forecast", "chronos_weekly", "actual"]
SUMMARY_COLS = ["run_week", "tenant_id", "customer_id", "family", "phase", "actual_total", "forecast_total", "p10_total", "p90_total"]
SKIPPED_COLS = ["run_week", "tenant_id", "customer_id", "family", "phase", "reason"]


class DataNotReady(RuntimeError):
    """The source data does not yet include the last complete week."""


@dataclass
class RunResult:
    run_week: date
    end: pd.Timestamp
    weekly: pd.DataFrame
    summary: pd.DataFrame
    metrics: pd.DataFrame
    skipped: pd.DataFrame
    meta: dict = field(default_factory=dict)


def _inputs(s: pd.Series, key, cut: pd.Timestamp, h: int, cal, use_cal: bool):
    tr = s.loc[:cut]
    y = tr.values.astype("float32")
    if not use_cal:
        return y
    future = pd.date_range(cut + W, periods=h, freq="W-MON")
    return {"target": y,
            "past_covariates": covariates(cal, key[0], tr.index),
            "future_covariates": covariates(cal, key[0], future)}


def _phase(series, cal, cfg: Settings, forecaster: Forecaster, cut: pd.Timestamp, h: int, phase: str, run_week: date):
    keys, skipped = [], []
    for key, s in series.items():
        why = eligibility(s, cut, cfg.min_history_weeks, cfg.min_nonzero_weeks, cfg.inactive_weeks)
        if why is None:
            keys.append(key)
        else:
            skipped.append(dict(run_week=run_week, tenant_id=key[0], customer_id=key[1], family=key[2], phase=phase, reason=why))
    out = forecaster.predict([_inputs(series[k], k, cut, h, cal, cfg.use_calendar) for k in keys], h)

    weeks = pd.date_range(cut + W, periods=h, freq="W-MON")
    wrows, srows = [], []
    for i, key in enumerate(keys):
        s = series[key]
        pattern = pattern_share(s, cut, h, cfg.pattern_years, cfg.pattern_smooth)
        fc = final_forecast(out.total[i], out.weekly[i], pattern, cfg.alpha)
        actual = s.reindex(weeks).values if phase == "holdout" else np.full(h, np.nan)
        base = dict(run_week=run_week, tenant_id=key[0], customer_id=key[1], family=key[2], phase=phase)
        for j, wk in enumerate(weeks):
            wrows.append({**base, "week_start": wk.date(), "forecast": float(fc[j]),
                          "chronos_weekly": float(max(out.weekly[i][j], 0.0)),
                          "actual": None if np.isnan(actual[j]) else float(actual[j])})
        srows.append({**base, "actual_total": None if phase == "future" else float(np.nansum(actual)),
                      "forecast_total": float(fc.sum()), "p10_total": float(max(out.p10[i], 0.0)),
                      "p90_total": float(max(out.p90[i], 0.0))})
    return (pd.DataFrame(wrows, columns=WEEKLY_COLS), pd.DataFrame(srows, columns=SUMMARY_COLS),
            pd.DataFrame(skipped, columns=SKIPPED_COLS))


def run_pipeline(cfg: Settings, source: DataSource, forecaster: Forecaster, as_of: date,
                 customer_ids: Sequence[int] | None = None, families: Sequence[str] | None = None,
                 progress: Callable[[str], None] | None = None) -> RunResult:
    say = progress or (lambda m: log.info(m))
    run_week = monday_of(as_of).date()
    end = last_complete_week(as_of)
    h, hold = cfg.horizon_weeks, cfg.holdout_weeks

    say(f"1/5 pulling data (as_of={as_of}, last complete week={end.date()})")
    weekly, calendar, items = source.load(end, customer_ids)
    if customer_ids is None and (weekly.empty or pd.to_datetime(weekly["week_start"]).max() < end):
        # a week with no rows would be read as "zero orders" and the forecast would be too low
        latest = None if weekly.empty else pd.to_datetime(weekly["week_start"]).max().date()
        raise DataNotReady(f"demand for the last complete week ({end.date()}) is not loaded yet; latest week in the source: {latest}")

    say("2/5 preprocessing: customer x product-family weekly series")
    series, dropped = build_family_series(weekly, items, end)
    if families is not None:
        series = {k: s for k, s in series.items() if k[2] in set(families)}
    cal = calendar_weekly(calendar)
    if cfg.use_calendar:
        for t in {k[0] for k in series}:
            if not calendar_covers(cal, t, end + h * W):
                log.warning("calendar for tenant %s does not reach %s; missing weeks count as 0 holidays", t, (end + h * W).date())

    say(f"3/5 holdout: forecasting the last {hold} weeks from data before them ({len(series)} series)")
    w_h, s_h, k_h = _phase(series, cal, cfg, forecaster, end - hold * W, hold, "holdout", run_week)

    say("4/5 computing WAPE, bias, accuracy on the holdout")
    metrics = compute_metrics(s_h, w_h, run_week)

    say(f"5/5 future: forecasting the next {h} weeks")
    w_f, s_f, k_f = _phase(series, cal, cfg, forecaster, end, h, "future", run_week)

    weekly_out = pd.concat([w_h, w_f], ignore_index=True)
    summary_out = pd.concat([s_h, s_f], ignore_index=True)
    skipped_out = pd.concat([k_h, k_f], ignore_index=True)
    meta = dict(run_week=run_week.isoformat(), last_complete_week=end.date().isoformat(),
                n_series_holdout=len(s_h), n_series_future=len(s_f), n_skipped=len(skipped_out),
                rows_without_family=dropped, settings=cfg.model_settings())
    say(f"done: {len(s_f)} series forecast, {len(skipped_out)} skipped")
    return RunResult(run_week, end, weekly_out, summary_out, metrics, skipped_out, meta)
