import pandas as pd

from app.pipeline import stages
from app.pipeline.backtest import run_backtest
from tests.conftest import END, FakeForecaster, make_settings

AS_OF = (END + pd.Timedelta(days=10)).date()


def test_three_stages_match_the_in_memory_backtest(tmp_path, source):
    cfg, base = make_settings(), str(tmp_path / "run1")
    m1 = stages.ingest(cfg, source, AS_OF, base)
    m2 = stages.preprocess(cfg, AS_OF, base)
    res, stored = stages.fit_evaluate(cfg, FakeForecaster(), AS_OF, base)
    direct, _ = run_backtest(cfg, source, FakeForecaster(), AS_OF)
    assert m1["rows_weekly"] > 0 and m2["n_series"] > 0
    for k in ("wape_total", "baseline_seasonal_naive_wape", "bias", "coverage_p10_p90", "n_series"):
        assert abs(res[k] - direct[k]) < 1e-9, k
    assert stored.meta["snapshot"] == base and (tmp_path / "run1" / "series.parquet").exists()


def test_preprocess_can_be_rerun_without_ingest_again(tmp_path, source):
    cfg, base = make_settings(), str(tmp_path / "r")
    stages.ingest(cfg, source, AS_OF, base)
    a = stages.preprocess(cfg, AS_OF, base)
    b = stages.preprocess(cfg, AS_OF, base)
    assert a == b
