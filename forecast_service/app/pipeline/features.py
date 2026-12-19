"""Step 2b - feature engineering: weekly calendar covariates (holiday days and plant-shutdown days per plant owner)."""
from __future__ import annotations

import numpy as np
import pandas as pd

COVARIATE_COLS = ["holiday_days", "shutdown_days"]


def calendar_weekly(calendar: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """For each tenant, count holiday days and shutdown days in every week (Monday to Sunday)."""
    cal = calendar.copy()
    cal["week_start"] = cal["day"] - pd.to_timedelta(cal["day"].dt.day_of_week, unit="D")
    return {
        t: g.groupby("week_start")[["is_holiday", "is_plant_shutdown"]].sum()
            .rename(columns={"is_holiday": "holiday_days", "is_plant_shutdown": "shutdown_days"})
        for t, g in cal.groupby("tenant_id")
    }


def covariates(cal: dict[int, pd.DataFrame], tenant: int, idx: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Covariate arrays for the weeks in `idx`. Weeks the calendar does not cover count as 0 (no holiday)."""
    cf = cal.get(tenant, pd.DataFrame(columns=COVARIATE_COLS)).reindex(idx, fill_value=0)
    return {c: cf[c].values.astype(float) for c in COVARIATE_COLS}


def calendar_covers(cal: dict[int, pd.DataFrame], tenant: int, last_week: pd.Timestamp) -> bool:
    cf = cal.get(tenant)
    return cf is not None and len(cf) > 0 and cf.index.max() >= last_week
