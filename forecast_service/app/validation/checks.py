"""Generic data checks. Each check takes a DataFrame + params from the config file and returns a CheckResult.

Nothing here knows about forecasting: to reuse the pipeline for another model, write another config file
(which table, which checks, which thresholds) and, if needed, register a new check in CHECKS.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd


@dataclass
class CheckResult:
    name: str
    passed: bool
    message: str


def required_columns(df: pd.DataFrame, *, columns: list[str]) -> CheckResult:
    missing = [c for c in columns if c not in df.columns]
    return CheckResult("required_columns", not missing,
                       f"missing columns: {missing}" if missing else f"all {len(columns)} columns present")


def latest_period_present(df: pd.DataFrame, *, date_column: str, expected: pd.Timestamp) -> CheckResult:
    """The newest period in the data must reach `expected` (e.g. the last complete week)."""
    if df.empty:
        return CheckResult("latest_period_present", False, "table is empty")
    latest = pd.to_datetime(df[date_column]).max()
    ok = latest >= expected
    return CheckResult("latest_period_present", ok,
                       f"latest {date_column} is {latest.date()}, expected at least {expected.date()}")


def row_count_drop(df: pd.DataFrame, *, date_column: str, expected: pd.Timestamp,
                   lookback_periods: int, max_drop_fraction: float, freq_days: int = 7) -> CheckResult:
    """Rows in the expected period must not fall more than `max_drop_fraction` below the recent average."""
    d = pd.to_datetime(df[date_column])
    step = pd.Timedelta(days=freq_days)
    last = int((d == expected).sum())
    prev_days = [expected - step * i for i in range(1, lookback_periods + 1)]
    prev = [int((d == p).sum()) for p in prev_days]
    prev = [n for n in prev if n > 0]
    if not prev:
        return CheckResult("row_count_drop", True, "no earlier periods to compare with; skipped")
    avg = sum(prev) / len(prev)
    floor = avg * (1 - max_drop_fraction)
    return CheckResult("row_count_drop", last >= floor,
                       f"{last} rows in {expected.date()} vs recent average {avg:.0f} (minimum allowed {floor:.0f})")


def no_negatives(df: pd.DataFrame, *, columns: list[str]) -> CheckResult:
    bad = {c: int((pd.to_numeric(df[c], errors="coerce") < 0).sum()) for c in columns if c in df.columns}
    bad = {c: n for c, n in bad.items() if n}
    return CheckResult("no_negatives", not bad, f"negative values: {bad}" if bad else "no negative values")


CHECKS: dict[str, Callable[..., CheckResult]] = {
    "required_columns": required_columns,
    "latest_period_present": latest_period_present,
    "row_count_drop": row_count_drop,
    "no_negatives": no_negatives,
}


def run_checks(df: pd.DataFrame, check_specs: list[dict], expected: pd.Timestamp) -> list[CheckResult]:
    """`check_specs` come from the config file: [{"check": "no_negatives", "columns": ["qty_pcs"]}, ...].
    Checks that need `expected` (the period that must be present) get it injected."""
    results = []
    for spec in check_specs:
        params = {k: v for k, v in spec.items() if k != "check"}
        fn = CHECKS[spec["check"]]
        if "expected" in fn.__code__.co_varnames[:fn.__code__.co_argcount + fn.__code__.co_kwonlyargcount]:
            params["expected"] = expected
        try:
            results.append(fn(df, **params))
        except Exception as e:  # a crashing check is a failed check, never a silent pass
            results.append(CheckResult(spec["check"], False, f"check crashed: {e!r}"))
    return results
