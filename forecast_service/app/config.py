"""All settings, read from environment variables (see .env.example). One place, no magic numbers elsewhere."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import lru_cache


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- where data comes from / goes to -------------------------------------------------------------------------
    gcp_project: str
    src_dataset_prep: str        # holds vw_weekly_demand
    src_dataset_raw: str         # holds calendar_days, items, product_families
    out_dataset: str             # forecast output tables are created here
    source: str                  # "bigquery" | "csv"   (csv = local files, for development and tests)
    store: str                   # "bigquery" | "local" (local = CSV files in local_store_dir)
    csv_dir: str
    local_store_dir: str
    # --- model ----------------------------------------------------------------------------------------------------
    model_id: str                # Hugging Face id or a local folder with the downloaded weights
    device: str                  # "cpu" | "cuda"
    batch_size: int
    preload_model: bool
    # --- forecasting ----------------------------------------------------------------------------------------------
    horizon_weeks: int           # future forecast length
    holdout_weeks: int           # last N weeks hidden from the model to compute WAPE / bias
    use_calendar: bool           # Chronos-3 with holiday + plant-shutdown covariates
    alpha: float                 # weight of last year's weekly pattern in the weekly shape (0 = Chronos-3's own shape)
    pattern_years: int
    pattern_smooth: int
    min_history_weeks: int
    min_nonzero_weeks: int
    inactive_weeks: int          # a series with no orders in this many weeks is skipped
    # --- service --------------------------------------------------------------------------------------------------
    stale_job_minutes: int       # a RUNNING job older than this is treated as dead
    max_realtime_series: int
    api_key: str | None

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.getenv
        return cls(
            gcp_project=e("GCP_PROJECT", "gen-lang-client-0630424939"),
            src_dataset_prep=e("BQ_DATASET_PREP", "erp_prep"),
            src_dataset_raw=e("BQ_DATASET_RAW", "erp_raw"),
            out_dataset=e("BQ_DATASET_OUT", "erp_forecast"),
            source=e("SOURCE", "bigquery"),
            store=e("STORE", "bigquery"),
            csv_dir=e("CSV_DIR", "data"),
            local_store_dir=e("LOCAL_STORE_DIR", "out"),
            model_id=e("MODEL_ID", "amazon/chronos-3"),
            device=e("DEVICE", "cpu"),
            batch_size=int(e("BATCH_SIZE", "32")),
            preload_model=_bool("PRELOAD_MODEL", False),
            horizon_weeks=int(e("HORIZON_WEEKS", "8")),
            holdout_weeks=int(e("HOLDOUT_WEEKS", "8")),
            use_calendar=_bool("USE_CALENDAR", True),
            alpha=float(e("ALPHA", "0.75")),
            pattern_years=int(e("PATTERN_YEARS", "2")),
            pattern_smooth=int(e("PATTERN_SMOOTH", "1")),
            min_history_weeks=int(e("MIN_HISTORY_WEEKS", "52")),
            min_nonzero_weeks=int(e("MIN_NONZERO_WEEKS", "60")),
            inactive_weeks=int(e("INACTIVE_WEEKS", "26")),
            stale_job_minutes=int(e("STALE_JOB_MINUTES", "90")),
            max_realtime_series=int(e("MAX_REALTIME_SERIES", "20")),
            api_key=e("API_KEY") or None,
        )

    def model_settings(self) -> dict:
        """The settings that change forecast values; stored with every run for audit."""
        keys = ("model_id", "use_calendar", "alpha", "pattern_years", "pattern_smooth", "horizon_weeks",
                "holdout_weeks", "min_history_weeks", "min_nonzero_weeks", "inactive_weeks")
        d = asdict(self)
        return {k: d[k] for k in keys}


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
