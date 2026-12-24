"""Human-readable gate report (Markdown): candidate vs seasonal naive vs current production, plus each rule's result.
Shown on the workflow run page so the reviewer can read it before approving."""
from __future__ import annotations

from app.gate.rules import Result

_ROWS = [("wape_total", "WAPE, holdout total (lower is better)"), ("bias", "Bias (0 is ideal)"),
         ("coverage_p10_p90", "P10-P90 coverage"), ("n_series", "Series scored"), ("holdout_weeks", "Holdout weeks")]


def _f(x) -> str:
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) and abs(x) < 1000 else str(x))


def render(candidate: dict, production: dict | None, results: list[Result], cfg: dict, image_tag: str,
           candidate_run_id: str, production_tag: str | None = None) -> str:
    base = candidate.get(cfg["baseline_metric"])
    lines = [f"## Quality gate: {'PASSED' if all(r.passed for r in results) else 'FAILED'}",
             f"Image `{image_tag}` (MLflow run `{candidate_run_id}`)", "",
             "### Comparison", "| Metric | This image | Seasonal naive | Production |", "|---|---|---|---|"]
    for key, label in _ROWS:
        naive = _f(base) if key == cfg["primary_metric"] else "-"
        prod = _f(production.get(key)) if production else "no production run yet"
        lines.append(f"| {label} | {_f(candidate.get(key))} | {naive} | {prod} |")
    if production and production_tag:
        lines.append(f"\nCurrent production image: `{production_tag}`")
    lines += ["", "### Rules", "| Rule | Result | Detail |", "|---|---|---|"]
    lines += [f"| {r.rule} | {'PASS' if r.passed else 'FAIL'} | {r.detail} |" for r in results]
    lines += ["", "Approving the next step promotes this image to production. Reject to keep the current production version."]
    return "\n".join(lines)
