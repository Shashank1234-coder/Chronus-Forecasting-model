"""Weekly batch without the API: python scripts/run_batch.py [--as-of 2026-12-21] [--force]

Use it from cron / Cloud Run Jobs / Airflow when you do not want to call the API. Exit code 0 = forecast available.
"""
import argparse
import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.container import build_container          # noqa: E402
from app.pipeline.preprocess import monday_of       # noqa: E402
from app.pipeline.run import run_pipeline           # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

p = argparse.ArgumentParser()
p.add_argument("--as-of", type=date.fromisoformat, default=date.today(), help="any date in the target week")
p.add_argument("--force", action="store_true", help="re-run even if the week already exists")
a = p.parse_args()

c = build_container()
run_week = monday_of(a.as_of).date()
if c.store.is_complete(run_week) and not a.force:
    print(f"forecast for week {run_week} already exists; use --force to re-run")
    sys.exit(0)

result = run_pipeline(c.settings, c.source, c.forecaster, a.as_of)
c.store.write_run(run_week, result)
overall = result.metrics[result.metrics.level == "overall"].iloc[0]
print(f"week {run_week}: {result.meta['n_series_future']} series forecast, {result.meta['n_skipped']} skipped | "
      f"holdout WAPE {overall.wape_total:.3f}  bias {overall.bias:+.3f}  accuracy {overall.accuracy:.3f}")
