-- Run once in BigQuery (Cloud Shell: bq query --use_legacy_sql=false < create_erp_ml.sql)
-- Replace nothing: project is taken from the active gcloud project.
CREATE SCHEMA IF NOT EXISTS erp_ml OPTIONS (location = 'asia-south1');

-- One row per registered version of a model. A stage change is a NEW row (append-only history).
CREATE TABLE IF NOT EXISTS erp_ml.model_registry (
  model_name    STRING NOT NULL,     -- e.g. 'chronos3-forecast'; lets other models reuse the table
  image_tag     STRING NOT NULL,     -- commit hash = the tag of the image in Artifact Registry
  image_uri     STRING,
  weights_id    STRING,              -- e.g. amazon/chronos-3
  weights_rev   STRING,              -- weights version / revision
  settings_json STRING,              -- ALPHA, USE_CALENDAR, horizons ... (Settings.model_settings())
  stage         STRING NOT NULL,     -- staging | production | retired
  registered_at TIMESTAMP NOT NULL,
  registered_by STRING               -- e.g. the GitHub run URL
)
PARTITION BY DATE(registered_at)
CLUSTER BY model_name, stage;

-- Backtest results (written by stage 5)
CREATE TABLE IF NOT EXISTS erp_ml.ml_runs (
  model_name    STRING NOT NULL,
  image_tag     STRING NOT NULL,
  run_at        TIMESTAMP NOT NULL,
  window_end    DATE,
  metric        STRING NOT NULL,     -- wape_total | bias | coverage_p10_p90 | baseline_wape_total ...
  value         FLOAT64,
  details_json  STRING
)
PARTITION BY DATE(run_at)
CLUSTER BY model_name, image_tag;
