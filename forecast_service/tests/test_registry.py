import json

import pytest

from app.registry import build_row, register_model


def row(**kw):
    base = dict(model_name="m", image_tag="abc123", image_uri="uri", weights_id="amazon/chronos-3",
                weights_rev="r1", settings={"alpha": 0.75, "use_calendar": True})
    return build_row(**{**base, **kw})


def test_row_has_expected_fields_and_defaults_to_staging():
    r = row()
    assert r["stage"] == "staging" and r["image_tag"] == "abc123"
    assert json.loads(r["settings_json"]) == {"alpha": 0.75, "use_calendar": True}


def test_bad_stage_rejected():
    with pytest.raises(ValueError):
        row(stage="live")


def test_missing_tag_rejected():
    with pytest.raises(ValueError):
        row(image_tag="")


class Client:
    def __init__(self, errors): self.errors, self.sent = errors, []
    def insert_rows_json(self, table, rows): self.sent.append((table, rows)); return self.errors


def test_register_writes_one_row():
    c = Client([]); register_model(c, "p.erp_ml.model_registry", row())
    assert c.sent[0][0] == "p.erp_ml.model_registry" and len(c.sent[0][1]) == 1


def test_register_raises_on_bq_errors():
    with pytest.raises(RuntimeError):
        register_model(Client([{"index": 0}]), "t", row())
