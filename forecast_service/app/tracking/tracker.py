"""MLflow tracking. One experiment per model_name; one run per (image_tag, backtest window).

Where things live:
  run params   -> settings that change forecasts (ALPHA, USE_CALENDAR, ...)
  run metrics  -> wape_total, bias, coverage_p10_p90, baseline_wape_total ...
  run tags     -> image_tag, stage (staging | production | retired), git/run URL
`mlflow` is passed in so tests can use a fake and the service does not need a tracking server to run.
"""
from __future__ import annotations

import os

STAGES = ("staging", "production", "retired")


def _auth_for_cloud_run(uri: str) -> None:
    """The MLflow server on Cloud Run is private: send a Google ID token. No-op for local / http servers."""
    if uri.startswith("https://") and not os.getenv("MLFLOW_TRACKING_TOKEN"):
        import google.auth.transport.requests
        from google.oauth2 import id_token
        os.environ["MLFLOW_TRACKING_TOKEN"] = id_token.fetch_id_token(google.auth.transport.requests.Request(), uri)


def log_backtest(*, model_name: str, image_tag: str, params: dict, metrics: dict, tags: dict | None = None,
                 window_end: str | None = None, stage: str = "staging", tracking_uri: str | None = None,
                 mlflow=None) -> str:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, not {stage!r}")
    if mlflow is None:
        import mlflow as _m
        mlflow = _m
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "")
    if not uri:
        raise ValueError("MLFLOW_TRACKING_URI is not set")
    _auth_for_cloud_run(uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(model_name)
    all_tags = {"image_tag": image_tag, "stage": stage, **({"window_end": window_end} if window_end else {}),
                **(tags or {})}
    with mlflow.start_run(run_name=f"{image_tag[:12]}") as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.set_tags(all_tags)
        return run.info.run_id


def set_stage(run_id: str, stage: str, mlflow=None) -> None:
    """Promote or retire a version: change the `stage` tag of its run."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, not {stage!r}")
    if mlflow is None:
        import mlflow as _m
        mlflow = _m
    mlflow.tracking.MlflowClient().set_tag(run_id, "stage", stage)
