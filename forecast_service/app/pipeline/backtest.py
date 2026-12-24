"""Stage A3 backtest: score the model on the last `holdout_weeks`, next to the seasonal-naive baseline.

Seasonal naive = "the same weeks one year ago". It is the floor the quality gate compares against.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from app.config import Settings
from app.data.source import DataSource
from app.pipeline.features import calendar_weekly
from app.pipeline.metrics import compute_metrics
from app.pipeline.model import Forecaster
from app.pipeline.preprocess import W, build_family_series, last_complete_week, monday_of
from app.pipeline.run import RunResult, _phase


def seasonal_naive_wape(series: dict, keys: list, cut: pd.Timestamp, hold: int) -> float:
    """WAPE of the holdout total if we had simply repeated the same weeks of last year."""
    weeks = pd.date_range(cut + W, periods=hold, freq="W-MON")
    last_year = weeks - pd.Timedelta(weeks=52)
    err = act = 0.0
    for k in keys:
        s = series[k]
        a = float(np.nansum(s.reindex(weeks).values))
        f = float(np.nansum(s.reindex(last_year).values))
        err += abs(a - f); act += a
    return err / act if act > 0 else float("nan")


def evaluate_holdout(cfg: Settings, series: dict, cal: dict, forecaster: Forecaster, as_of: date
                     ) -> tuple[dict, RunResult]:
    """Stage 3 core: forecast the holdout, score it against actuals and the seasonal-naive baseline."""
    end = last_complete_week(as_of)
    hold = cfg.holdout_weeks
    cut = end - hold * W
    run_week = monday_of(as_of).date()

    w_h, s_h, skipped = _phase(series, cal, cfg, forecaster, cut, hold, "holdout", run_week)
    if s_h.empty:
        raise RuntimeError("backtest has no eligible series; check the data and MIN_* settings")
    metrics_df = compute_metrics(s_h, w_h, run_week)
    overall = metrics_df.query("level == 'overall'").iloc[0]
    keys = [(r.tenant_id, r.customer_id, r.family) for r in s_h.itertuples()]
    inside = ((s_h["actual_total"] >= s_h["p10_total"]) & (s_h["actual_total"] <= s_h["p90_total"])).mean()
    scores = {
        "wape_total": float(overall["wape_total"]),
        "baseline_seasonal_naive_wape": seasonal_naive_wape(series, keys, cut, hold),
        "bias": float(overall["bias"]),
        "coverage_p10_p90": float(inside),
        "n_series": float(len(s_h)),
        "holdout_weeks": float(hold),
        "window_end": end.date().isoformat(),
    }
    stored = RunResult(run_week, end, w_h, s_h, metrics_df, skipped,
                       meta=dict(run_week=run_week.isoformat(), last_complete_week=end.date().isoformat(),
                                 kind="backtest", n_series_holdout=len(s_h), n_series_future=0,
                                 n_skipped=len(skipped), settings=cfg.model_settings()))
    return scores, stored


def run_backtest(cfg: Settings, source: DataSource, forecaster: Forecaster, as_of: date) -> tuple[dict, RunResult]:
    """All three stages in memory (used by tests and local runs). The cloud job runs them as separate stages."""
    end = last_complete_week(as_of)
    weekly, calendar, items = source.load(end)
    series, _ = build_family_series(weekly, items, end)
    return evaluate_holdout(cfg, series, calendar_weekly(calendar), forecaster, as_of)
