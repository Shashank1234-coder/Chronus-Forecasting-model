"""Where forecasts live. BigQueryStore is production; LocalStore keeps the same tables as CSV files (dev and tests).

Rules both follow:
  * a run_week is AVAILABLE only when forecast_runs has a row for it; that row is written last, after all data
  * re-running a run_week replaces its rows (delete + append), so a rerun never duplicates
  * forecast_jobs is an append-only event log; the latest event of a job is its status
"""
from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Protocol

import pandas as pd

from app.config import Settings
from app.data.tables import CLUSTER, DATE_COLS, RUN_TABLES, TABLES

FILTER_COLS = ("customer_id", "family", "phase")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Store(Protocol):
    def ensure(self) -> None: ...
    def is_complete(self, run_week: date) -> bool: ...
    def write_run(self, run_week: date, result) -> None: ...
    def read(self, table: str, run_week: date, customer_id: int | None = None, family: str | None = None,
             phase: str | None = None, limit: int = 10000) -> pd.DataFrame: ...
    def log_job(self, job_id: str, run_week: date, status: str, message: str = "") -> None: ...
    def latest_job(self, run_week: date) -> dict | None: ...
    def get_job(self, job_id: str) -> dict | None: ...


def _frames(result) -> dict[str, pd.DataFrame]:
    n_series = int(result.meta.get("n_series_future", 0))
    runs = pd.DataFrame([dict(run_week=result.run_week, completed_at=_now(), n_series=n_series,
                              n_skipped=int(result.meta.get("n_skipped", 0)),
                              config_json=json.dumps(result.meta, default=str))])
    return {"forecast_weekly": result.weekly, "forecast_summary": result.summary,
            "forecast_metrics": result.metrics, "forecast_skipped": result.skipped, "forecast_runs": runs}


# ---------------------------------------------------------------------------------------------------------------------
class LocalStore:
    def __init__(self, folder: str):
        self.dir = Path(folder)

    def _path(self, table: str) -> Path:
        return self.dir / f"{table}.csv"

    def _read_all(self, table: str) -> pd.DataFrame:
        p = self._path(table)
        cols = [c for c, _ in TABLES[table]]
        return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=cols)

    def ensure(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)

    def is_complete(self, run_week: date) -> bool:
        runs = self._read_all("forecast_runs")
        return bool((runs["run_week"].astype(str) == run_week.isoformat()).any())

    def write_run(self, run_week: date, result) -> None:
        self.ensure()
        frames = _frames(result)
        for table in RUN_TABLES + ["forecast_runs"]:                         # marker table last
            old = self._read_all(table)
            old = old[old["run_week"].astype(str) != run_week.isoformat()]
            new = frames[table].copy()
            for c in new.columns:
                if c in DATE_COLS:
                    new[c] = new[c].astype(str)
            pd.concat([old, new], ignore_index=True).to_csv(self._path(table), index=False)

    def read(self, table, run_week, customer_id=None, family=None, phase=None, limit=10000) -> pd.DataFrame:
        df = self._read_all(table)
        df = df[df["run_week"].astype(str) == run_week.isoformat()]
        for col, val in (("customer_id", customer_id), ("family", family), ("phase", phase)):
            if val is not None and col in df.columns:
                df = df[df[col] == val]
        return df.head(limit).reset_index(drop=True)

    def log_job(self, job_id, run_week, status, message="") -> None:
        self.ensure()
        row = pd.DataFrame([dict(job_id=job_id, run_week=run_week.isoformat(), status=status,
                                 ts=_now().isoformat(), message=message)])
        old = self._read_all("forecast_jobs")
        pd.concat([old, row], ignore_index=True).to_csv(self._path("forecast_jobs"), index=False)

    def _latest(self, df: pd.DataFrame) -> dict | None:
        if df.empty:
            return None
        r = df.sort_values("ts").iloc[-1]
        return {k: (None if pd.isna(v) else v) for k, v in r.to_dict().items()}

    def latest_job(self, run_week):
        df = self._read_all("forecast_jobs")
        return self._latest(df[df["run_week"].astype(str) == run_week.isoformat()])

    def get_job(self, job_id):
        df = self._read_all("forecast_jobs")
        return self._latest(df[df["job_id"] == job_id])


# ---------------------------------------------------------------------------------------------------------------------
class BigQueryStore:
    def __init__(self, s: Settings):
        from google.cloud import bigquery
        self.bq = bigquery
        self.s = s
        self.client = bigquery.Client(project=s.gcp_project)
        self.dataset = f"{s.gcp_project}.{s.out_dataset}"

    def _tid(self, table: str) -> str:
        return f"{self.dataset}.{table}"

    def _schema(self, table: str):
        return [self.bq.SchemaField(n, t) for n, t in TABLES[table]]

    def ensure(self) -> None:
        bq = self.bq
        self.client.create_dataset(bq.Dataset(self.dataset), exists_ok=True)
        for table in TABLES:
            t = bq.Table(self._tid(table), schema=self._schema(table))
            if any(c == "run_week" for c, _ in TABLES[table]) and table != "forecast_jobs":
                t.time_partitioning = bq.TimePartitioning(field="run_week")
            if table in CLUSTER:
                t.clustering_fields = CLUSTER[table]
            self.client.create_table(t, exists_ok=True)

    def _q(self, sql: str, params: list):
        return self.client.query(sql, job_config=self.bq.QueryJobConfig(query_parameters=params))

    def is_complete(self, run_week: date) -> bool:
        rows = list(self._q(f"SELECT COUNT(1) AS n FROM `{self._tid('forecast_runs')}` WHERE run_week = @rw",
                            [self.bq.ScalarQueryParameter("rw", "DATE", run_week)]).result())
        return rows[0]["n"] > 0

    def _replace(self, table: str, df: pd.DataFrame, run_week: date) -> None:
        self._q(f"DELETE FROM `{self._tid(table)}` WHERE run_week = @rw",
                [self.bq.ScalarQueryParameter("rw", "DATE", run_week)]).result()
        if df.empty:
            return
        cfg = self.bq.LoadJobConfig(schema=self._schema(table), write_disposition="WRITE_APPEND")
        self.client.load_table_from_dataframe(df, self._tid(table), job_config=cfg).result()

    def write_run(self, run_week: date, result) -> None:
        self.ensure()
        frames = _frames(result)
        for table in RUN_TABLES + ["forecast_runs"]:                         # marker table last
            self._replace(table, frames[table], run_week)

    def read(self, table, run_week, customer_id=None, family=None, phase=None, limit=10000) -> pd.DataFrame:
        bq = self.bq
        cols = {c for c, _ in TABLES[table]}
        where, params = ["run_week = @rw"], [bq.ScalarQueryParameter("rw", "DATE", run_week)]
        for col, typ, val in (("customer_id", "INT64", customer_id), ("family", "STRING", family), ("phase", "STRING", phase)):
            if val is not None and col in cols:
                where.append(f"{col} = @{col}")
                params.append(bq.ScalarQueryParameter(col, typ, val))
        params.append(bq.ScalarQueryParameter("lim", "INT64", int(limit)))
        order = "ORDER BY customer_id, family, phase, week_start" if table == "forecast_weekly" else ""
        return self._q(f"SELECT * FROM `{self._tid(table)}` WHERE {' AND '.join(where)} {order} LIMIT @lim",
                       params).to_dataframe()

    def log_job(self, job_id, run_week, status, message="") -> None:
        row = dict(job_id=job_id, run_week=run_week.isoformat(), status=status, ts=_now().isoformat(), message=message[:2000])
        cfg = self.bq.LoadJobConfig(schema=self._schema("forecast_jobs"), write_disposition="WRITE_APPEND")
        self.client.load_table_from_json([row], self._tid("forecast_jobs"), job_config=cfg).result()

    def _job_query(self, where: str, params: list) -> dict | None:
        rows = list(self._q(f"""SELECT job_id, run_week, status, ts, message FROM `{self._tid('forecast_jobs')}`
                                WHERE {where} ORDER BY ts DESC LIMIT 1""", params).result())
        return dict(rows[0]) if rows else None

    def latest_job(self, run_week):
        return self._job_query("run_week = @rw", [self.bq.ScalarQueryParameter("rw", "DATE", run_week)])

    def get_job(self, job_id):
        return self._job_query("job_id = @j", [self.bq.ScalarQueryParameter("j", "STRING", job_id)])


def make_store(s: Settings) -> Store:
    if s.store == "local":
        return LocalStore(s.local_store_dir)
    if s.store == "bigquery":
        return BigQueryStore(s)
    raise ValueError(f"STORE must be 'bigquery' or 'local', not {s.store!r}")


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]
