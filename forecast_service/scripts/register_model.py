"""Stage 4: python scripts/register_model.py --image-tag <commit> [--stage staging]

Writes one row to erp_ml.model_registry. Needs BigQuery write access (the GitHub service account).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings            # noqa: E402
from app.registry import STAGES, build_row, register_model  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--image-tag", required=True)
p.add_argument("--image-uri")
p.add_argument("--model-name", default=os.getenv("MODEL_NAME", "chronos3-forecast"))
p.add_argument("--stage", default="staging", choices=STAGES)
p.add_argument("--registered-by", default=os.getenv("GITHUB_SERVER_URL", "") and
               f"{os.getenv('GITHUB_SERVER_URL')}/{os.getenv('GITHUB_REPOSITORY')}/actions/runs/{os.getenv('GITHUB_RUN_ID')}")
p.add_argument("--dataset", default="erp_ml")
a = p.parse_args()

s = get_settings()
row = build_row(model_name=a.model_name, image_tag=a.image_tag, image_uri=a.image_uri, weights_id=s.model_id,
                weights_rev=os.getenv("WEIGHTS_REVISION", "unpinned"), settings=s.model_settings(),
                stage=a.stage, registered_by=a.registered_by or None)

from google.cloud import bigquery               # noqa: E402
register_model(bigquery.Client(project=s.gcp_project), f"{s.gcp_project}.{a.dataset}.model_registry", row)
print(f"registered {a.model_name}:{a.image_tag} as {a.stage}")
