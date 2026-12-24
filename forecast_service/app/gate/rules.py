"""Quality gate rules. Pure functions: metrics in, pass/fail out. All thresholds come from a JSON config file,
so another model gets its own config (metric names, margins) without code changes."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Result:
    rule: str
    passed: bool
    detail: str


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def evaluate(candidate: dict, production: dict | None, cfg: dict) -> list[Result]:
    pm, bm = cfg["primary_metric"], cfg["baseline_metric"]
    out: list[Result] = []

    c, b = candidate.get(pm), candidate.get(bm)
    if _ok(c) and _ok(b):
        limit = b * (1 - cfg["min_improvement_vs_baseline"])
        out.append(Result("beats_baseline", c < limit, f"{pm} {c:.3f} vs baseline {b:.3f} (must be below {limit:.3f})"))
    else:
        out.append(Result("beats_baseline", False, f"missing or NaN metric: {pm}={c}, {bm}={b}"))

    if production is None:
        out.append(Result("not_worse_than_production", True, "no production run yet; passes automatically"))
    else:
        p = production.get(pm)
        if _ok(c) and _ok(p):
            limit = p * (1 + cfg["max_regression_vs_production"])
            out.append(Result("not_worse_than_production", c <= limit,
                              f"{pm} {c:.3f} vs production {p:.3f} (must be at most {limit:.3f})"))
        else:
            out.append(Result("not_worse_than_production", False, f"missing or NaN metric: {pm}={c}, production={p}"))

    n = candidate.get("n_series")
    out.append(Result("enough_series", _ok(n) and n >= cfg["min_series"], f"{n} series (need {cfg['min_series']})"))
    bias = candidate.get("bias")
    out.append(Result("bias_in_range", _ok(bias) and abs(bias) <= cfg["max_abs_bias"],
                      f"bias {bias} (limit +/-{cfg['max_abs_bias']})"))
    lo, hi = cfg["coverage_range"]
    cov = candidate.get("coverage_p10_p90")
    out.append(Result("coverage_in_range", _ok(cov) and lo <= cov <= hi, f"P10-P90 coverage {cov} (range {lo}-{hi})"))
    return out
