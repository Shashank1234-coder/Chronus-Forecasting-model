"""Step 4 - accuracy of the holdout: WAPE, bias, accuracy.

  WAPE (total)  = sum |actual_total - forecast_total| / sum actual_total      over series (the planners' number)
  WAPE (weekly) = sum |actual_week  - forecast_week|  / sum actual            (stricter; includes weekly timing)
  bias          = sum forecast_total / sum actual_total - 1                   (negative = under-forecast)
  accuracy      = max(0, 1 - WAPE total)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLS = ["run_week", "level", "key", "n_series", "actual_total", "forecast_total",
        "wape_total", "wape_weekly", "bias", "accuracy"]


def _one(level: str, key: str, summ: pd.DataFrame, wk: pd.DataFrame, run_week) -> dict:
    a, f = summ["actual_total"].sum(), summ["forecast_total"].sum()
    wape = float(np.abs(summ["actual_total"] - summ["forecast_total"]).sum() / a) if a > 0 else np.nan
    wa = wk["actual"].sum()
    wape_w = float(np.abs(wk["actual"] - wk["forecast"]).sum() / wa) if wa > 0 else np.nan
    return dict(run_week=run_week, level=level, key=key, n_series=len(summ), actual_total=float(a),
                forecast_total=float(f), wape_total=wape, wape_weekly=wape_w,
                bias=float(f / a - 1) if a > 0 else np.nan,
                accuracy=max(0.0, 1 - wape) if wape == wape else np.nan)


def compute_metrics(summary: pd.DataFrame, weekly: pd.DataFrame, run_week) -> pd.DataFrame:
    """summary / weekly: the holdout rows only (they carry `actual`). Returns overall, per-customer and per-family rows."""
    if summary.empty:
        return pd.DataFrame(columns=COLS)
    rows = [_one("overall", "all", summary, weekly, run_week)]
    for level, col in (("customer", "customer_id"), ("family", "family")):
        for k, g in summary.groupby(col):
            rows.append(_one(level, str(k), g, weekly[weekly[col] == k], run_week))
    return pd.DataFrame(rows, columns=COLS)
