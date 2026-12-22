import json
from pathlib import Path

import pandas as pd

from app.validation import run_checks

CFG = json.loads((Path(__file__).resolve().parents[1] / "app/validation/erp_prep.json").read_text())["checks"]
END = pd.Timestamp("2026-11-30")


def good_df(n_weeks=8, per_week=10):
    weeks = pd.date_range(end=END, periods=n_weeks, freq="W-MON")
    return pd.DataFrame([dict(tenant_id=1, customer_id=c, sku_id=1, week_start=w, qty_pcs=100.0)
                         for w in weeks for c in range(per_week)])


def failed(results):
    return {r.name for r in results if not r.passed}


def test_good_data_passes():
    assert failed(run_checks(good_df(), CFG, END)) == set()


def test_missing_last_week_fails():
    df = good_df()
    df = df[df.week_start < END]
    assert "latest_period_present" in failed(run_checks(df, CFG, END))


def test_missing_column_fails():
    df = good_df().drop(columns=["qty_pcs"])
    assert "required_columns" in failed(run_checks(df, CFG, END))


def test_row_count_drop_fails():
    df = good_df()
    keep = ~((df.week_start == END) & (df.customer_id >= 2))   # 2 rows left vs ~10 usual
    assert "row_count_drop" in failed(run_checks(df[keep], CFG, END))


def test_small_row_count_change_passes():
    df = good_df()
    keep = ~((df.week_start == END) & (df.customer_id >= 7))   # 7 vs 10: within the 50% limit
    assert "row_count_drop" not in failed(run_checks(df[keep], CFG, END))


def test_negative_quantity_fails():
    df = good_df()
    df.loc[0, "qty_pcs"] = -5
    assert "no_negatives" in failed(run_checks(df, CFG, END))


def test_empty_table_fails():
    assert "latest_period_present" in failed(run_checks(good_df().iloc[0:0], CFG, END))


def test_check_that_crashes_counts_as_failed():
    res = run_checks(good_df(), [{"check": "no_negatives", "columns": ["qty_pcs"], "bogus": 1}], END)
    assert failed(res) == {"no_negatives"}
