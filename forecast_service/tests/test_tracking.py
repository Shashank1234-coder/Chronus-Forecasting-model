import pytest

from app.tracking import log_backtest


class Run:
    class info: run_id = "r1"
    def __enter__(self): return self
    def __exit__(self, *a): return False


class FakeMlflow:
    def __init__(self): self.calls = {}
    def set_tracking_uri(self, u): self.calls["uri"] = u
    def set_experiment(self, n): self.calls["exp"] = n
    def start_run(self, run_name=None): self.calls["run_name"] = run_name; return Run()
    def log_params(self, p): self.calls["params"] = p
    def log_metrics(self, m): self.calls["metrics"] = m
    def set_tags(self, t): self.calls["tags"] = t


def test_logs_params_metrics_and_tags():
    m = FakeMlflow()
    rid = log_backtest(model_name="chronos3", image_tag="abcdef1234567890", params={"alpha": 0.75},
                       metrics={"wape_total": 0.43}, tracking_uri="http://localhost:5000", mlflow=m)
    assert rid == "r1" and m.calls["exp"] == "chronos3"
    assert m.calls["params"] == {"alpha": "0.75"} and m.calls["metrics"] == {"wape_total": 0.43}
    assert m.calls["tags"]["stage"] == "staging" and m.calls["tags"]["image_tag"] == "abcdef1234567890"


def test_bad_stage_and_missing_uri(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(ValueError):
        log_backtest(model_name="m", image_tag="t", params={}, metrics={}, stage="live", mlflow=FakeMlflow())
    with pytest.raises(ValueError):
        log_backtest(model_name="m", image_tag="t", params={}, metrics={}, mlflow=FakeMlflow())
