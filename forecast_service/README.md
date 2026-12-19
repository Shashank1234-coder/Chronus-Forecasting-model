# Customer x product-family forecast service (Chronos-3)

Weekly batch + on-demand API. Forecasts weekly quantity per **tenant x customer x product family**, scores the last 8 weeks
(holdout) with WAPE / bias / accuracy, and forecasts the next 8 weeks. Results are stored in BigQuery.

## How it flows

```
GET /forecast (API1) ── this week in BigQuery? ── yes ──► read rows from BigQuery, 200
                                    │ no
                                    ▼
                          start job (same as API2), 202 "running, a couple of minutes"
                                    │            (client calls API1 again later -> 200)
POST /forecast/run (API2) ──► background job (1 worker thread)
                                1 pull data (BigQuery)         app/data/source.py
                                2 preprocess + features        app/pipeline/preprocess.py, features.py
                                3 Chronos-3 + calendar         app/pipeline/model.py, shape.py
                                4 holdout -> WAPE, bias        app/pipeline/metrics.py
                                5 future 8 weeks               app/pipeline/run.py
                                write BigQuery, marker row LAST  app/data/store.py
```

A week is "available" only when `forecast_runs` has a row for it, and that row is written after all other tables, so a
half-written run is never served.

## Folder layout

```
forecast_service/
  app/
    main.py              FastAPI app (uvicorn app.main:app)
    config.py            all settings, from environment variables
    container.py         wires source, store, model, job manager
    api/routes.py        API1, API2, jobs, realtime, health
    services/jobs.py     background job runner (queue of 1, status in memory + BigQuery)
    data/source.py       BigQuerySource / CsvSource
    data/store.py        BigQueryStore / LocalStore (same tables as CSV)
    data/tables.py       output table schemas
    pipeline/            preprocess, features, model, shape, metrics, run
  scripts/run_batch.py   the weekly batch without the API (cron / Cloud Run Job)
  tests/                 14 tests, run in seconds with a fake model (no BigQuery, no weights)
```

## Run it

```bash
pip install -r requirements.txt
gcloud auth application-default login        # BigQuery access
export GCP_PROJECT=<your project>            # see .env.example for every setting
uvicorn app.main:app --host 0.0.0.0 --port 8080 --workers 1
```

Use **one worker process**: the model is held in memory and jobs are queued inside the process. Parallelism comes from the
background thread, not from workers. Set `PRELOAD_MODEL=true` so the first job does not pay the model load time.
Windows PowerShell: `$env:GCP_PROJECT="..."` instead of `export`.

Local run without BigQuery (development): `SOURCE=csv STORE=local CSV_DIR=../data LOCAL_STORE_DIR=out`.
`python -m pytest` runs the tests.

## Endpoints

| | |
|---|---|
| `GET /forecast` **(API1)** | `?as_of=&customer_id=&family=&phase=future\|holdout\|all&view=weekly\|summary\|metrics&limit=`. 200 with rows if this week's run exists; otherwise starts the job and returns **202** with `job_id` and `Retry-After: 60`. |
| `POST /forecast/run` **(API2)** | body `{"as_of": "2026-12-09", "force": false}`. Returns **202 + job_id immediately**; the batch runs in the background and writes to BigQuery. Already available -> 200 (unless `force`). A second call while a job runs returns the same job. |
| `GET /jobs/{job_id}` | `QUEUED / RUNNING / SUCCEEDED / FAILED` plus message. |
| `POST /forecast/realtime` | `{"customer_id": 1045, "family": "Tray"}`: computed now for one customer (max 20 series), **not stored**. |
| `GET /health` | liveness. |

"This week" = the Monday-to-Sunday week containing `as_of` (default today). The data used ends at the **last complete
week** before it. If `X-API-Key` is configured (`API_KEY`), every call except `/health` needs it.

## BigQuery tables (dataset `BQ_DATASET_OUT`, default `erp_forecast`, created automatically)

| Table | Content |
|---|---|
| `forecast_weekly` | series x week, `phase` = holdout / future; `forecast`, `chronos_weekly` (before weekly shaping), `actual` (holdout) |
| `forecast_summary` | series x phase: `actual_total`, `forecast_total`, `p10_total`, `p90_total` |
| `forecast_metrics` | holdout `wape_total`, `wape_weekly`, `bias`, `accuracy`: overall, per customer, per family |
| `forecast_skipped` | series not forecast and why (`short_history`, `too_few_order_weeks`, `inactive`) |
| `forecast_runs` | completion marker per `run_week` (written last) |
| `forecast_jobs` | append-only job event log |

Metrics: `WAPE total = sum|actual_total - forecast_total| / sum actual_total` over series, `bias = sum forecast / sum actual - 1`
(negative = under-forecast), `accuracy = 1 - WAPE total`. `wape_weekly` also counts weekly timing and is much higher.

## Weekly schedule

Call `POST /forecast/run` once a week, e.g. Monday 06:00 (Cloud Scheduler / cron), after the weekend's orders are loaded.
If the source does not yet contain the last complete week, the job **fails with a clear message instead of treating the
missing week as zero demand**; schedule a retry. Or run `python scripts/run_batch.py` from the scheduler instead of the API.

## Forecast settings (all in `config.py` / environment)

`USE_CALENDAR=true` runs Chronos-3 with holiday and plant-shutdown covariates. `ALPHA` is the weight of last year's weekly
pattern in the weekly shape (the 8-week total always comes from Chronos-3). The backtest in the notebook scored
`ALPHA=0` to `0.25` best and `ALPHA=0.75` with `PATTERN_SMOOTH=1` clearly worse on weekly error (about 12%); the
defaults here follow the choice made for Phase 1, so change them in one place if you want the safer shape.

## Known limits

* One job at a time; a run for the whole portfolio takes minutes on CPU (about 1.5 s per series per pass with covariates).
* The BigQuery code paths (source, store) could not be run without credentials at build time; the local equivalents are tested.
  Column types assumed: `customer_id`, `tenant_id`, `sku_id` are integers.
* Churn, promotion and price signals are not used yet.
