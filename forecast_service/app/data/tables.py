"""Output table definitions (BigQuery schema, in dataset BQ_DATASET_OUT). The local store uses the same columns."""

TABLES: dict[str, list[tuple[str, str]]] = {
    # one row per series x week: the holdout (forecast vs actual) and the future forecast
    "forecast_weekly": [
        ("run_week", "DATE"), ("tenant_id", "INT64"), ("customer_id", "INT64"), ("family", "STRING"),
        ("phase", "STRING"),                      # 'holdout' | 'future'
        ("week_start", "DATE"), ("forecast", "FLOAT64"),
        ("chronos_weekly", "FLOAT64"),            # Chronos-3's own weekly median, before the weekly shaping
        ("actual", "FLOAT64"),                    # NULL for the future
    ],
    # one row per series x phase: the total over the horizon
    "forecast_summary": [
        ("run_week", "DATE"), ("tenant_id", "INT64"), ("customer_id", "INT64"), ("family", "STRING"),
        ("phase", "STRING"), ("actual_total", "FLOAT64"), ("forecast_total", "FLOAT64"),
        ("p10_total", "FLOAT64"), ("p90_total", "FLOAT64"),
    ],
    # WAPE / bias / accuracy of the holdout: overall, per customer, per family
    "forecast_metrics": [
        ("run_week", "DATE"), ("level", "STRING"), ("key", "STRING"), ("n_series", "INT64"),
        ("actual_total", "FLOAT64"), ("forecast_total", "FLOAT64"),
        ("wape_total", "FLOAT64"), ("wape_weekly", "FLOAT64"), ("bias", "FLOAT64"), ("accuracy", "FLOAT64"),
    ],
    # series that were not forecast, with the reason
    "forecast_skipped": [
        ("run_week", "DATE"), ("tenant_id", "INT64"), ("customer_id", "INT64"), ("family", "STRING"),
        ("phase", "STRING"), ("reason", "STRING"),
    ],
    # completion marker, written LAST: a run_week is "available" only when it has a row here
    "forecast_runs": [
        ("run_week", "DATE"), ("completed_at", "TIMESTAMP"), ("n_series", "INT64"), ("n_skipped", "INT64"),
        ("config_json", "STRING"),
    ],
    # append-only job event log (QUEUED / RUNNING / SUCCEEDED / FAILED); never updated
    "forecast_jobs": [
        ("job_id", "STRING"), ("run_week", "DATE"), ("status", "STRING"), ("ts", "TIMESTAMP"), ("message", "STRING"),
    ],
}

RUN_TABLES = ["forecast_weekly", "forecast_summary", "forecast_metrics", "forecast_skipped"]
CLUSTER = {"forecast_weekly": ["customer_id", "family"], "forecast_summary": ["customer_id", "family"]}
DATE_COLS = {"run_week", "week_start"}
