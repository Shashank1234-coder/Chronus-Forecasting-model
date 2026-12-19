"""Weekly shaping: spread Chronos-3's horizon TOTAL over the weeks.

    weekly_t = T * ( alpha * p_t + (1 - alpha) * c_t / sum(c) )

T = Chronos-3 total, c = Chronos-3 weekly median, p = last year's share of each week in the horizon total.
alpha = 0 keeps Chronos-3's own shape; alpha = 1 uses last year's pattern only. The total is always T.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

W = pd.Timedelta(weeks=1)


def pattern_share(s: pd.Series, cut: pd.Timestamp, h: int, years: int, smooth: int) -> np.ndarray | None:
    """Average share of each week in the h-week total, from the same weeks `years` years before. None if no history."""
    if smooth > 1:
        s = s.rolling(smooth, center=True, min_periods=1).mean()
    shares = []
    for y in range(1, years + 1):
        v = s.loc[cut + W * (1 - 52 * y): cut + W * (h - 52 * y)].values
        if len(v) == h and v.sum() > 0:
            shares.append(v / v.sum())
    return np.mean(shares, axis=0) if shares else None


def normalise(x: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, None)
    return x / x.sum() if x.sum() > 0 else fallback


def final_forecast(total: float, chronos_weekly: np.ndarray, pattern: np.ndarray | None, alpha: float) -> np.ndarray:
    h = len(chronos_weekly)
    equal = np.full(h, 1 / h)
    own = normalise(np.asarray(chronos_weekly, dtype=float), equal)
    p = equal if pattern is None else pattern
    return max(float(total), 0.0) * (alpha * p + (1 - alpha) * own)
