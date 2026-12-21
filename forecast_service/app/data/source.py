"""Step 1 - pull the data. BigQuerySource is production; CsvSource reads the same three tables from local files."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import pandas as pd

from app.config import Settings


class DataSource(Protocol):
    def load(self, end: pd.Timestamp, customer_ids: Sequence[int] | None = None
             ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return (weekly, calendar, items).

        weekly:   tenant_id, customer_id, sku_id, week_start, qty_pcs   (only weeks that had orders; week_start <= end)
        calendar: tenant_id, day, is_holiday, is_plant_shutdown
        items:    sku_id, tenant_id, family
        """


def _clean(weekly: pd.DataFrame, calendar: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    weekly = weekly.copy()
    weekly["week_start"] = pd.to_datetime(weekly["week_start"]).dt.tz_localize(None)
    calendar = calendar.copy()
    calendar["day"] = pd.to_datetime(calendar["day"]).dt.tz_localize(None)
    return weekly, calendar


class CsvSource:
    def __init__(self, csv_dir: str):
        self.dir = Path(csv_dir)

    def load(self, end, customer_ids=None):
        weekly = pd.read_csv(self.dir / "weekly_demand.csv.gz", parse_dates=["week_start"])
        calendar = pd.read_csv(self.dir / "calendar_days.csv.gz", parse_dates=["day"])
        items = pd.read_csv(self.dir / "items.csv")[["sku_id", "tenant_id", "family"]]
        weekly = weekly[weekly.week_start <= end]
        if customer_ids is not None:
            weekly = weekly[weekly.customer_id.isin(list(customer_ids))]
        weekly, calendar = _clean(weekly, calendar)
        return weekly, calendar, items


class BigQuerySource:
    def __init__(self, s: Settings):
        from google.cloud import bigquery
        self.bq = bigquery
        self.s = s
        self.client = bigquery.Client(project=s.gcp_project)

    def load(self, end, customer_ids=None):
        bq, s = self.bq, self.s
        params = [bq.ScalarQueryParameter("end", "DATE", end.date())]
        cust_filter = ""
        if customer_ids is not None:
            cust_filter = "AND customer_id IN UNNEST(@cids)"
            params.append(bq.ArrayQueryParameter("cids", "INT64", [int(c) for c in customer_ids]))
        cfg = bq.QueryJobConfig(query_parameters=params)

        weekly = self.client.query(f"""
            SELECT tenant_id, customer_id, sku_id, CAST(week_start AS TIMESTAMP) AS week_start, ROUND(qty_pcs) AS qty_pcs
            FROM `{s.gcp_project}.{s.src_dataset_prep}.vw_weekly_demand`
            WHERE date_basis = 'order' AND week_start <= @end {cust_filter}""", job_config=cfg).to_dataframe()
        calendar = self.client.query(f"""
            SELECT tenant_id, CAST(day AS TIMESTAMP) AS day, CAST(is_holiday AS INT64) AS is_holiday,
                   CAST(is_plant_shutdown AS INT64) AS is_plant_shutdown
            FROM `{s.gcp_project}.{s.src_dataset_raw}.calendar_days`""").to_dataframe()
        items = self.client.query(f"""
            SELECT i.sku_id, i.tenant_id, f.name AS family
            FROM `{s.gcp_project}.{s.src_dataset_raw}.items` i
            JOIN `{s.gcp_project}.{s.src_dataset_raw}.product_families` f USING (family_id)""").to_dataframe()
        weekly, calendar = _clean(weekly, calendar)
        return weekly, calendar, items


def make_source(s: Settings) -> DataSource:
    if s.source == "csv":
        return CsvSource(s.csv_dir)
    if s.source == "bigquery":
        return BigQuerySource(s)
    raise ValueError(f"SOURCE must be 'bigquery' or 'csv', not {s.source!r}")
