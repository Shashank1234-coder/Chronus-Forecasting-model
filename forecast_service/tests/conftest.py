import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings                       # noqa: E402
from app.pipeline.model import ForecastOut            # noqa: E402

END = pd.Timestamp("2026-11-30")                       # a Monday


def make_settings(**over) -> Settings:
    base = Settings.from_env()
    d = {**base.__dict__, "source": "csv", "store": "local", "use_calendar": True, "min_nonzero_weeks": 20,
         "min_history_weeks": 52, "inactive_weeks": 26, "horizon_weeks": 8, "holdout_weeks": 8, **over}
    return Settings(**d)


class FakeForecaster:
    """Stands in for Chronos-3: forecasts the mean of the last 8 weeks, flat. Records how it was called."""

    def __init__(self):
        self.calls = []

    def load(self):
        pass

    def predict(self, inputs, horizon):
        self.calls.append((len(inputs), horizon))
        tot, wk = [], []
        for x in inputs:
            y = x["target"] if isinstance(x, dict) else x
            m = float(np.mean(y[-8:]))
            tot.append(m * horizon); wk.append(np.full(horizon, m))
        t = np.array(tot)
        return ForecastOut(t, t * 0.7, t * 1.3, np.array(wk).reshape(len(inputs), horizon))


class FakeSource:
    """Two customers with 3 years of weekly orders; customer 3 stopped ordering a year ago (inactive)."""

    def __init__(self):
        rng = np.random.default_rng(0)
        weeks = pd.date_range("2023-01-02", END, freq="W-MON")
        rows = []
        for cust, fam_skus in {1: (10, 11), 2: (20,), 3: (30,)}.items():
            for sku in fam_skus:
                for w in weeks:
                    if cust == 3 and w > END - pd.Timedelta(weeks=60):
                        continue
                    if rng.random() < 0.6:
                        rows.append(dict(tenant_id=1, customer_id=cust, sku_id=sku, week_start=w,
                                         qty_pcs=float(rng.integers(100, 1000))))
        self.weekly = pd.DataFrame(rows)
        days = pd.date_range("2023-01-01", "2028-01-01", freq="D")
        self.calendar = pd.DataFrame(dict(tenant_id=1, day=days, is_holiday=(days.day_of_year % 90 == 0).astype(int),
                                          is_plant_shutdown=0))
        self.items = pd.DataFrame(dict(sku_id=[10, 11, 20, 30], tenant_id=1,
                                       family=["Mono carton", "Mono carton", "Tray", "Tray"]))

    def load(self, end, customer_ids=None):
        w = self.weekly[self.weekly.week_start <= end]
        if customer_ids is not None:
            w = w[w.customer_id.isin(list(customer_ids))]
        return w, self.calendar, self.items


@pytest.fixture
def settings():
    return make_settings()


@pytest.fixture
def source():
    return FakeSource()
