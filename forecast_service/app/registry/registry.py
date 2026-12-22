"""Stage 4: record an image version in erp_ml.model_registry. Generic: nothing here is Chronos-specific except
the settings dict the caller passes in."""
from __future__ import annotations

import json
from datetime import datetime, timezone

STAGES = ("staging", "production", "retired")


def build_row(*, model_name: str, image_tag: str, image_uri: str | None, weights_id: str | None,
              weights_rev: str | None, settings: dict, stage: str = "staging",
              registered_by: str | None = None, now: datetime | None = None) -> dict:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, not {stage!r}")
    if not model_name or not image_tag:
        raise ValueError("model_name and image_tag are required")
    return {
        "model_name": model_name, "image_tag": image_tag, "image_uri": image_uri,
        "weights_id": weights_id, "weights_rev": weights_rev,
        "settings_json": json.dumps(settings, sort_keys=True, default=str),
        "stage": stage,
        "registered_at": (now or datetime.now(timezone.utc)).isoformat(),
        "registered_by": registered_by,
    }


def register_model(client, table: str, row: dict) -> None:
    """`client` is a google.cloud.bigquery.Client (or a fake with insert_rows_json)."""
    errors = client.insert_rows_json(table, [row])
    if errors:
        raise RuntimeError(f"could not write to {table}: {errors}")
