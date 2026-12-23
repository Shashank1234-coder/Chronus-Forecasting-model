import numpy as np
import pandas as pd

from app.pipeline.backtest import run_backtest, seasonal_naive_wape
from tests.conftest import END, make_settings


def test_seasonal_naive_wape_is_zero_for_a_perfectly_seasonal_series():
    idx = pd.date_range("2024-01-01", periods=120, freq="W-MON")
    s = pd.Series(np.tile(np.arange(1, 53, dtype=float), 3)[:120], index=idx)
    cut = idx[-9]
    assert seasonal_naive_wape({("a",): s}, [("a",)], cut, 8) == 0.0


def test_backtest_returns_metrics_and_baseline(source):
    from tests.conftest import FakeForecaster
    res, stored = run_backtest(make_settings(), source, FakeForecaster(), (END + pd.Timedelta(days=10)).date())
    for k in ("wape_total", "baseline_seasonal_naive_wape", "bias", "coverage_p10_p90", "n_series"):
        assert k in res
    assert 0 <= res["coverage_p10_p90"] <= 1 and res["n_series"] > 0
    assert not stored.summary.empty and stored.meta["kind"] == "backtest" and set(stored.weekly.phase) == {"holdout"}
