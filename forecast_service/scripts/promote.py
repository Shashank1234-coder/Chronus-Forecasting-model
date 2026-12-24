"""Stage: python scripts/promote.py --image-tag <commit>

Makes this image's run the production version (stage tag) and retires the previous one.
Refuses unless the run is tagged gate=passed by quality_gate.py.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlflow                                    # noqa: E402
from mlflow.tracking import MlflowClient         # noqa: E402

from app.tracking.tracker import _auth_for_cloud_run   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--image-tag", required=True)
p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "app/gate/chronos3.json"))
a = p.parse_args()
model_name = json.loads(Path(a.config).read_text())["model_name"]

uri = os.environ["MLFLOW_TRACKING_URI"]
_auth_for_cloud_run(uri)
mlflow.set_tracking_uri(uri)
client = MlflowClient()
exp = client.get_experiment_by_name(model_name)
runs = client.search_runs([exp.experiment_id], f"tags.image_tag = '{a.image_tag}'", order_by=["start_time DESC"], max_results=1)
if not runs:
    sys.exit(f"no run for image tag {a.image_tag}")
new = runs[0]
if new.data.tags.get("gate") != "passed":
    sys.exit("refusing to promote: this run has not passed the quality gate")
for old in client.search_runs([exp.experiment_id], "tags.stage = 'production'"):
    if old.info.run_id != new.info.run_id:
        client.set_tag(old.info.run_id, "stage", "retired")
client.set_tag(new.info.run_id, "stage", "production")
if os.getenv("GITHUB_RUN_ID"):
    client.set_tag(new.info.run_id, "promoted_by_run", f"{os.getenv('GITHUB_SERVER_URL')}/{os.getenv('GITHUB_REPOSITORY')}/actions/runs/{os.getenv('GITHUB_RUN_ID')}")
print(f"image {a.image_tag} is now production")
