from datetime import date

import numpy as np
import pandas as pd

from app.pipeline.metrics import compute_metrics
from app.pipeline.preprocess import build_family_series, eligibility, last_complete_week, monday_of
from app.pipeline.run import run_pipeline
from app.pipeline.shape import final_forecast, pattern_share
from tests.conftest import END, FakeForecaster


def test_week_arithmetic():
    assert monday_of("2026-12-23") == pd.Timestamp("2026-12-21")          # a Wednesday
    assert last_complete_week(date(2026, 12, 23)) == pd.Timestamp("2026-12-14")
    assert last_complete_week(date(2026, 12, 21)) == pd.Timestamp("2026-12-14")   # Monday: the new week just began


def test_family_series_are_dense_and_summed(source):
    weekly, _, items = source.load(END)
    series, dropped = build_family_series(weekly, items, END)
    assert dropped == 0
    s = series[(1, 1, "Mono carton")]
    assert s.index[-1] == END and (s.index[1:] - s.index[:-1] == pd.Timedelta(weeks=1)).all()   # no gaps
    raw = weekly[(weekly.customer_id == 1)].groupby("week_start").qty_pcs.sum()
    assert np.isclose(s.sum(), raw.sum())                                                       # SKUs added together


def test_eligibility_reasons(source):
    weekly, _, items = source.load(END)
    series, _ = build_family_series(weekly, items, END)
    assert eligibility(series[(1, 1, "Mono carton")], END, 52, 20, 26) is None
    assert eligibility(series[(1, 3, "Tray")], END, 52, 20, 26) == "inactive"
    assert eligibility(series[(1, 1, "Mono carton")].iloc[-30:], END, 52, 20, 26) == "short_history"


def test_shape_keeps_the_total():
    c = np.array([5.0, 5, 5, 5, 6, 6, 6, 6])
    p = np.array([0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05])
    for alpha in (0, 0.25, 0.75, 1):
        assert np.isclose(final_forecast(1000, c, p, alpha).sum(), 1000)
    assert np.allclose(final_forecast(1000, c, p, 1), 1000 * p)               # alpha 1 = last year's pattern
    assert np.allclose(final_forecast(1000, c, p, 0), 1000 * c / c.sum())     # alpha 0 = Chronos-3's own shape
    assert np.isclose(final_forecast(1000, c, None, 0.75).sum(), 1000)        # no history -> equal weeks, still the total
    assert (final_forecast(-5, c, p, 0.5) == 0).all()                          # negative totals are clipped


def test_pattern_share_sums_to_one(source):
    weekly, _, items = source.load(END)
    s = build_family_series(weekly, items, END)[0][(1, 1, "Mono carton")]
    p = pattern_share(s, END, 8, 2, 1)
    assert p is not None and np.isclose(p.sum(), 1)


def test_metrics_wape_and_bias():
    summ = pd.DataFrame(dict(customer_id=[1, 2], family=["A", "B"], actual_total=[100.0, 300.0], forecast_total=[80.0, 330.0]))
    wk = pd.DataFrame(dict(customer_id=[1, 2], family=["A", "B"], actual=[100.0, 300.0], forecast=[80.0, 330.0]))
    m = compute_metrics(summ, wk, date(2026, 12, 21)).set_index(["level", "key"])
    o = m.loc[("overall", "all")]
    assert np.isclose(o.wape_total, 50 / 400) and np.isclose(o.bias, 410 / 400 - 1) and np.isclose(o.accuracy, 1 - 50 / 400)
    assert np.isclose(m.loc[("customer", "1")].bias, -0.2)


def test_stale_source_is_refused_not_forecast_as_zero(settings, source):
    import pytest
    from app.pipeline.run import DataNotReady
    with pytest.raises(DataNotReady):                      # as_of 2026-12-16 needs week 2026-12-07; the source ends 2026-11-30
        run_pipeline(settings, source, FakeForecaster(), date(2026, 12, 16))


def test_run_pipeline_end_to_end(settings, source):
    fc = FakeForecaster()
    res = run_pipeline(settings, source, fc, date(2026, 12, 9))              # a Wednesday; its week started Mon 2026-12-07
    assert res.end == END and res.run_week == date(2026, 12, 7)              # last complete week = 2026-11-30
    fut = res.weekly[res.weekly.phase == "future"]
    hold = res.weekly[res.weekly.phase == "holdout"]
    assert fut.week_start.min() == (END + pd.Timedelta(weeks=1)).date() and fut.week_start.nunique() == 8
    assert hold.week_start.max() == END.date() and hold.actual.notna().all() and fut.actual.isna().all()
    assert set(map(tuple, fut[["customer_id", "family"]].drop_duplicates().values)) == {(1, "Mono carton"), (2, "Tray")}
    assert (res.skipped.reason == "inactive").any() and (res.skipped.customer_id == 3).all()
    tot = res.summary.set_index(["customer_id", "family", "phase"])
    for (c, f, ph), row in tot.iterrows():                                   # weekly rows add up to the total
        w = res.weekly[(res.weekly.customer_id == c) & (res.weekly.family == f) & (res.weekly.phase == ph)]
        assert np.isclose(w.forecast.sum(), row.forecast_total)
    assert {"overall", "customer", "family"} == set(res.metrics.level)
    assert fc.calls[0][1] == 8 and fc.calls[1][1] == 8                        # holdout then future, 8 weeks each
