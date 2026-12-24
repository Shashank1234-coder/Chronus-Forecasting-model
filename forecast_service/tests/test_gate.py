import json
from pathlib import Path

from app.gate import evaluate, render

CFG = json.loads((Path(__file__).resolve().parents[1] / "app/gate/chronos3.json").read_text())
GOOD = dict(wape_total=0.35, baseline_seasonal_naive_wape=0.40, bias=0.05, coverage_p10_p90=0.8, n_series=60.0)


def failed(res):
    return {r.rule for r in res if not r.passed}


def test_good_candidate_with_no_production_passes():
    assert failed(evaluate(GOOD, None, CFG)) == set()


def test_loses_to_baseline_fails():
    assert "beats_baseline" in failed(evaluate({**GOOD, "wape_total": 0.43}, None, CFG))


def test_regression_vs_production_uses_margin():
    prod = {"wape_total": 0.34}
    assert failed(evaluate(GOOD, prod, CFG)) == set()                              # 0.35 <= 0.34*1.05
    assert "not_worse_than_production" in failed(evaluate({**GOOD, "wape_total": 0.38}, prod, CFG))


def test_sanity_rules():
    assert "enough_series" in failed(evaluate({**GOOD, "n_series": 3.0}, None, CFG))
    assert "bias_in_range" in failed(evaluate({**GOOD, "bias": -0.6}, None, CFG))
    assert "coverage_in_range" in failed(evaluate({**GOOD, "coverage_p10_p90": 0.1}, None, CFG))


def test_missing_or_nan_metric_fails():
    assert "beats_baseline" in failed(evaluate({**GOOD, "wape_total": float("nan")}, None, CFG))
    assert "beats_baseline" in failed(evaluate({k: v for k, v in GOOD.items() if k != "wape_total"}, None, CFG))


def test_report_shows_candidate_baseline_production_and_rules():
    prod = {"wape_total": 0.34, "bias": 0.0}
    md = render(GOOD, prod, evaluate(GOOD, prod, CFG), CFG, "abc123", "run1", "oldtag")
    assert "PASSED" in md and "abc123" in md and "0.350" in md and "0.400" in md and "0.340" in md
    assert "beats_baseline" in md and "oldtag" in md


def test_report_without_production():
    md = render({**GOOD, "wape_total": 0.5}, None, evaluate({**GOOD, "wape_total": 0.5}, None, CFG), CFG, "t", "r")
    assert "FAILED" in md and "no production run yet" in md
