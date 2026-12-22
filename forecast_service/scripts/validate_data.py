"""Stage 2: python scripts/validate_data.py [--as-of 2026-12-21] [--config app/validation/erp_prep.json]

Exit code 0 = all checks passed, 1 = at least one failed (the pipeline must stop).
Uses SOURCE=bigquery (default) or SOURCE=csv like the rest of the service.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings                  # noqa: E402
from app.data.source import make_source               # noqa: E402
from app.pipeline.preprocess import last_complete_week  # noqa: E402
from app.validation import run_checks                 # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--as-of", type=date.fromisoformat, default=date.today())
p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "app/validation/erp_prep.json"))
a = p.parse_args()

cfg = json.loads(Path(a.config).read_text())
expected = last_complete_week(a.as_of)
weekly, _, _ = make_source(get_settings()).load(expected)
results = run_checks(weekly, cfg["checks"], expected)

for r in results:
    print(f"{'PASS' if r.passed else 'FAIL'}  {r.name}: {r.message}")
sys.exit(0 if all(r.passed for r in results) else 1)
