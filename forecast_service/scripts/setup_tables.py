"""One-time: create a dataset and the forecast tables in it, so jobs only need write access to existing tables.

python scripts/setup_tables.py --dataset erp_backtest
Needs BigQuery admin-level rights on the dataset (run it yourself in Cloud Shell, not in CI).
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings            # noqa: E402
from app.data.store import BigQueryStore        # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
a = p.parse_args()
s = replace(get_settings(), out_dataset=a.dataset)
BigQueryStore(s).ensure()
print(f"dataset {s.gcp_project}.{a.dataset} and its forecast tables are ready")
