import time
from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.container import build_container
from app.data.store import LocalStore
from app.main import create_app
from tests.conftest import FakeForecaster, FakeSource, make_settings

AS_OF = "2026-12-09"        # week starting Mon 2026-12-07; last complete week 2026-11-30


@pytest.fixture
def client(tmp_path):
    s = make_settings(local_store_dir=str(tmp_path))
    c = build_container(s, source=FakeSource(), store=LocalStore(str(tmp_path)), forecaster=FakeForecaster())
    with TestClient(create_app(c)) as cl:
        cl.container = c
        yield cl


def wait_ready(client, params, tries=100):
    for _ in range(tries):
        r = client.get("/forecast", params=params)
        if r.status_code == 200:
            return r
        time.sleep(0.1)
    raise AssertionError("forecast never became ready")


def test_api1_starts_job_then_serves_from_store(client):
    r = client.get("/forecast", params={"as_of": AS_OF})
    assert r.status_code == 202                                               # not in the store -> job started
    body = r.json()
    assert body["status"] == "running" and body["newly_started"] is True and r.headers["Retry-After"]
    assert "couple of minutes" in body["message"]

    r2 = client.get("/forecast", params={"as_of": AS_OF})                     # asked again while it runs / after
    assert r2.status_code in (200, 202)
    if r2.status_code == 202:
        assert r2.json()["job_id"] == body["job_id"] and r2.json()["newly_started"] is False   # same job, not a second

    ready = wait_ready(client, {"as_of": AS_OF}).json()
    assert ready["status"] == "ready" and ready["count"] == 16                # 2 series x 8 future weeks
    assert {row["phase"] for row in ready["data"]} == {"future"}
    job = client.get(f"/jobs/{body['job_id']}").json()
    assert job["status"] == "SUCCEEDED"


def test_api1_filters_views_and_no_recompute(client):
    wait_ready_after_run = client.post("/forecast/run", json={"as_of": AS_OF})
    assert wait_ready_after_run.status_code == 202
    wait_ready(client, {"as_of": AS_OF})
    calls_before = len(client.container.forecaster.calls)

    r = client.get("/forecast", params={"as_of": AS_OF, "customer_id": 1, "family": "Mono carton", "phase": "all"}).json()
    assert r["count"] == 16 and {x["customer_id"] for x in r["data"]} == {1}          # holdout + future
    summ = client.get("/forecast", params={"as_of": AS_OF, "view": "summary"}).json()
    assert summ["count"] == 2 and "p10_total" in summ["data"][0]
    met = client.get("/forecast", params={"as_of": AS_OF, "view": "metrics"}).json()
    overall = [m for m in met["data"] if m["level"] == "overall"][0]
    assert overall["accuracy"] is not None and overall["wape_total"] is not None
    assert len(client.container.forecaster.calls) == calls_before                      # reads never re-run the model


def test_api2_is_async_and_idempotent(client):
    r = client.post("/forecast/run", json={"as_of": AS_OF})
    assert r.status_code == 202 and r.json()["job_id"]
    again = client.post("/forecast/run", json={"as_of": AS_OF})
    assert again.json()["job_id"] == r.json()["job_id"] or again.status_code == 200    # no duplicate job
    wait_ready(client, {"as_of": AS_OF})
    done = client.post("/forecast/run", json={"as_of": AS_OF})
    assert done.status_code == 200 and done.json()["status"] == "ready"                # already there
    forced = client.post("/forecast/run", json={"as_of": AS_OF, "force": True})
    assert forced.status_code == 202
    for _ in range(100):
        if client.get(f"/jobs/{forced.json()['job_id']}").json()["status"] == "SUCCEEDED":
            break
        time.sleep(0.1)
    assert client.get("/forecast", params={"as_of": AS_OF}).json()["count"] == 16      # replaced, not duplicated


def test_failed_job_is_reported_and_retryable(client):
    boom = client.container.forecaster
    boom.predict = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("model exploded"))
    job_id = client.post("/forecast/run", json={"as_of": AS_OF}).json()["job_id"]
    for _ in range(100):
        j = client.get(f"/jobs/{job_id}").json()
        if j["status"] == "FAILED":
            break
        time.sleep(0.1)
    assert j["status"] == "FAILED" and "model exploded" in j["message"]
    r = client.get("/forecast", params={"as_of": AS_OF})
    assert r.status_code == 202 and r.json()["newly_started"] is True                   # a failed job does not block a retry


def test_realtime_does_not_write(client):
    r = client.post("/forecast/realtime", json={"customer_id": 1, "as_of": AS_OF})
    assert r.status_code == 200 and r.json()["realtime"] is True and len(r.json()["summary"]) == 2
    assert not client.container.store.is_complete(date(2026, 12, 7))                    # nothing stored
    assert client.post("/forecast/realtime", json={"customer_id": 999, "as_of": AS_OF}).status_code == 404


def test_api_key(tmp_path):
    s = make_settings(local_store_dir=str(tmp_path), api_key="secret")
    c = build_container(s, source=FakeSource(), store=LocalStore(str(tmp_path)), forecaster=FakeForecaster())
    with TestClient(create_app(c)) as cl:
        assert cl.get("/forecast", params={"as_of": AS_OF}).status_code == 401
        assert cl.get("/forecast", params={"as_of": AS_OF}, headers={"X-API-Key": "secret"}).status_code == 202
        assert cl.get("/health").status_code == 200
