"""Stage A4: python scripts/quality_gate.py --image-tag <commit> [--config app/gate/chronos3.json]

Reads the backtest run of this image from MLflow, applies the rules, tags the run gate=passed|failed.
Exit code 0 = passed, 1 = failed (the pipeline stops). Needs MLFLOW_TRACKING_URI (+ MLFLOW_TRACKING_TOKEN on Cloud Run).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow                                    # noqa: E402
from mlflow.tracking import MlflowClient         # noqa: E402

from app.gate import evaluate, render            # noqa: E402
from app.tracking.tracker import _auth_for_cloud_run   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--image-tag", required=True)
p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "app/gate/chronos3.json"))
a = p.parse_args()
cfg = json.loads(Path(a.config).read_text())

uri = os.environ["MLFLOW_TRACKING_URI"]
_auth_for_cloud_run(uri)
mlflow.set_tracking_uri(uri)
client = MlflowClient()
exp = client.get_experiment_by_name(cfg["model_name"])
if exp is None:
    sys.exit(f"experiment {cfg['model_name']!r} not found in MLflow")

mine = client.search_runs([exp.experiment_id], f"tags.image_tag = '{a.image_tag}'", order_by=["start_time DESC"], max_results=1)
if not mine:
    sys.exit(f"no backtest run found for image tag {a.image_tag}; run the backtest first")
prod = client.search_runs([exp.experiment_id], "tags.stage = 'production'", order_by=["start_time DESC"], max_results=1)
prod = [r for r in prod if r.info.run_id != mine[0].info.run_id]

results = evaluate(mine[0].data.metrics, prod[0].data.metrics if prod else None, cfg)
for r in results:
    print(f"{'PASS' if r.passed else 'FAIL'}  {r.rule}: {r.detail}")
report = render(mine[0].data.metrics, prod[0].data.metrics if prod else None, results, cfg, a.image_tag,
                mine[0].info.run_id, prod[0].data.tags.get("image_tag") if prod else None)
print(report)
if os.getenv("GITHUB_STEP_SUMMARY"):                       # shown on the workflow run page for the reviewer
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
        f.write(report + "\n")
passed = all(r.passed for r in results)
client.set_tag(mine[0].info.run_id, "gate", "passed" if passed else "failed")
print("GATE", "PASSED" if passed else "FAILED")
sys.exit(0 if passed else 1)
