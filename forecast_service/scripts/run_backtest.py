"""Stage A3: python scripts/run_backtest.py --image-tag <commit> [--as-of 2026-12-21] [--stage staging]

Runs the holdout backtest with the model baked into this image and logs it to MLflow (needs MLFLOW_TRACKING_URI).
Runs as a Cloud Run Job started by the backtest workflow.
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
from app.pipeline.model import ChronosForecaster    # noqa: E402
from app.pipeline.backtest import run_backtest      # noqa: E402
from app.tracking import log_backtest               # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
p = argparse.ArgumentParser()
p.add_argument("--image-tag", required=True)
p.add_argument("--as-of", type=date.fromisoformat, default=date.today())
p.add_argument("--model-name", default=os.getenv("MODEL_NAME", "chronos3-forecast"))
p.add_argument("--stage", default="staging")
a = p.parse_args()

s = get_settings()
# Results go to the dataset in BQ_DATASET_OUT. For backtests that must be a separate dataset (erp_backtest),
# never the production erp_forecast: a re-run of a run_week replaces that week's rows.
source, forecaster, store = make_source(s), ChronosForecaster(s), make_store(s)
forecaster.load()
res, stored = run_backtest(s, source, forecaster, a.as_of)
store.write_run(stored.run_week, stored)
window_end = res.pop("window_end")
run_id = log_backtest(model_name=a.model_name, image_tag=a.image_tag, params=s.model_settings(), metrics=res,
                      window_end=window_end, stage=a.stage)
print(f"backtest logged to MLflow run {run_id}: {res}")
