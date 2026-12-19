"""Step 2a - preprocessing: week arithmetic, dense customer x product-family weekly series, eligibility rules."""
from __future__ import annotations

import pandas as pd

W = pd.Timedelta(weeks=1)
Key = tuple  # (tenant_id, customer_id, family)


def monday_of(d) -> pd.Timestamp:
    t = pd.Timestamp(d).normalize()
    return t - pd.Timedelta(days=t.weekday())


def last_complete_week(as_of) -> pd.Timestamp:
    """Monday of the last fully finished week: the week containing `as_of` is still in progress."""
    return monday_of(as_of) - W


def build_family_series(weekly: pd.DataFrame, items: pd.DataFrame, end: pd.Timestamp
                        ) -> tuple[dict[Key, pd.Series], int]:
    """Add the SKUs of a customer within a product family into one dense weekly series per (tenant, customer, family).

    The raw data only has weeks that had orders. Each series is filled with 0 from its first order week to `end`.
    Returns (series, number of weekly rows dropped because the SKU has no family).
    """
    fam = items.drop_duplicates("sku_id").set_index("sku_id")["family"]
    df = weekly.assign(family=weekly["sku_id"].map(fam))
    dropped = int(df["family"].isna().sum())
    df = df.dropna(subset=["family"])
    ws = pd.to_datetime(df["week_start"]).dt.normalize()
    df = df.assign(week_start=ws - pd.to_timedelta(ws.dt.day_of_week, unit="D"))          # snap to Monday
    df = df[df.week_start <= end]
    grouped = df.groupby(["tenant_id", "customer_id", "family", "week_start"], as_index=False)["qty_pcs"].sum()

    series: dict[Key, pd.Series] = {}
    for key, part in grouped.groupby(["tenant_id", "customer_id", "family"]):
        s = part.set_index("week_start")["qty_pcs"].astype(float)
        series[key] = s.reindex(pd.date_range(s.index.min(), end, freq="W-MON"), fill_value=0.0)
    return series, dropped


def eligibility(s: pd.Series, cut: pd.Timestamp, min_history_weeks: int, min_nonzero_weeks: int,
                inactive_weeks: int) -> str | None:
    """None if the series can be forecast from data up to `cut`, otherwise the reason it is skipped."""
    tr = s.loc[:cut]
    if len(tr) < min_history_weeks:
        return "short_history"
    if int((tr > 0).sum()) < min_nonzero_weeks:
        return "too_few_order_weeks"
    if int((tr.iloc[-inactive_weeks:] > 0).sum()) == 0:
        return "inactive"
    return None
