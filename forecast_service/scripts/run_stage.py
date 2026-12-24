"""Run one backtest stage: python scripts/run_stage.py --stage ingest|preprocess|fit-evaluate|all --run-id <id> --image-tag <commit>

Files are passed between stages through SNAPSHOT_ROOT/<run-id>/ (default gs://<project>-ml/snapshots).
Each stage is started as an execution of the same Cloud Run Job with different arguments.
"""
import argparse
import logging
import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings                 # noqa: E402
from app.data.source import make_source             # noqa: E402
from app.data.store import make_store               # noqa: E402
from app.pipeline import stages                     # noqa: E402
from app.pipeline.artifacts import join             # noqa: E402
from app.pipeline.model import ChronosForecaster    # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
p = argparse.ArgumentParser()
p.add_argument("--stage", required=True, choices=["ingest", "preprocess", "fit-evaluate", "all"])
p.add_argument("--run-id", required=True)
p.add_argument("--image-tag", required=True)
p.add_argument("--as-of", type=date.fromisoformat, default=date.today())
p.add_argument("--model-name", default=os.getenv("MODEL_NAME", "chronos3-forecast"))
p.add_argument("--mlflow-stage", default="staging")
a = p.parse_args()

s = get_settings()
root = os.getenv("SNAPSHOT_ROOT", f"gs://{s.gcp_project}-ml/snapshots")
base = join(root, a.run_id)
todo = ["ingest", "preprocess", "fit-evaluate"] if a.stage == "all" else [a.stage]

if "ingest" in todo:
    print("ingest:", stages.ingest(s, make_source(s), a.as_of, base))
if "preprocess" in todo:
    print("preprocess:", stages.preprocess(s, a.as_of, base))
if "fit-evaluate" in todo:
    from app.tracking import log_backtest              # noqa: E402
    forecaster = ChronosForecaster(s)
    forecaster.load()
    # Results go to BQ_DATASET_OUT, which for backtests must be erp_backtest (never the production erp_forecast).
    res, stored = stages.fit_evaluate(s, forecaster, a.as_of, base)
    make_store(s).write_run(stored.run_week, stored)
    window_end = res.pop("window_end")
    run_id = log_backtest(model_name=a.model_name, image_tag=a.image_tag,
                          params={**s.model_settings(), "snapshot": base}, metrics=res,
                          window_end=window_end, stage=a.mlflow_stage, tags={"snapshot": base})
    print(f"backtest logged to MLflow run {run_id}: {res}")
