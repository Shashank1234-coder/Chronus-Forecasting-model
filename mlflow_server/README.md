# MLflow server on Google Cloud

Experiment tracking for the forecasting models: runs, parameters, metrics and a `stage` tag
(`staging` / `production` / `retired`) per image version. Forecast outputs stay in BigQuery.

## What runs where

| Piece | Service | Name |
|---|---|---|
| MLflow server (private) | Cloud Run | `mlflow-server`, region `asia-south1` |
| Metadata (runs, metrics, tags) | Cloud SQL Postgres 15, `db-f1-micro` | instance `mlflow-db`, database `mlflow`, user `mlflow` |
| DB password | Secret Manager | `mlflow-db-pass` (never in Git) |
| Artifacts | GCS | `gs://gen-lang-client-0630424939-ml/mlflow/` |
| Chronos-3 weights | GCS, same bucket | `gs://gen-lang-client-0630424939-ml/models/chronos-3/v1/` |
| Server image | Artifact Registry | `asia-south1-docker.pkg.dev/gen-lang-client-0630424939/forecast-model/mlflow-server:<commit>` |
| Server identity | Service account | `mlflow-server@gen-lang-client-0630424939.iam.gserviceaccount.com` |

The server runs 1 worker, 2 CPU, 2 GiB, `min-instances=0` (scales to zero, wakes on the first request, about
10-30 s cold start). Only Cloud SQL is always on (about $10-15 / month); the rest is near zero when idle.

## Status

| Step | Status |
|---|---|
| Bucket, Cloud SQL, DB secret, `mlflow-server` service account and its roles | Done (manual, once) |
| Server image and Cloud Run deploy | Done; the URL answers `403 Forbidden` without a login, which is correct (private) |
| `mlflow-server.yml` workflow (deploy only if missing) | Merged |
| Chronos-3 weights uploaded to `models/chronos-3/v1/` | Verify: `gcloud storage ls gs://gen-lang-client-0630424939-ml/models/chronos-3/v1/` |
| Forecast job/service identity can read the bucket and call MLflow | Not done yet |
| `MLFLOW_TRACKING_URI` set as a GitHub variable | Not done yet |
| Backtest and quality gate log to MLflow (`app/tracking/`) | Code exists, not wired into the pipeline yet |

## Open the UI (the service is private on purpose)

```bash
gcloud run services proxy mlflow-server --region=asia-south1 --project=gen-lang-client-0630424939
```
Cloud Shell: Web Preview -> port 8080. Locally with gcloud installed: http://localhost:8080.
Needs `roles/run.invoker` on the service for your Google account. Do not make the service public: MLflow has no login.

## One-time setup (Cloud Shell)

Set the variables again in every new Cloud Shell session; empty variables were the cause of several errors.
```bash
PROJECT_ID=gen-lang-client-0630424939; REGION=asia-south1; BUCKET=$PROJECT_ID-ml
SA=mlflow-server@$PROJECT_ID.iam.gserviceaccount.com
gcloud config set project $PROJECT_ID
gcloud services enable sqladmin.googleapis.com run.googleapis.com secretmanager.googleapis.com storage.googleapis.com
```

1. Bucket and weights
```bash
gcloud storage buckets create gs://$BUCKET --location=$REGION --uniform-bucket-level-access
hf download amazon/chronos-3 --local-dir chronos-3        # huggingface_hub 2.x: the command is `hf`
gcloud storage cp -r chronos-3/* gs://$BUCKET/models/chronos-3/v1/
```
2. Cloud SQL and the password secret
```bash
gcloud sql instances create mlflow-db --database-version=POSTGRES_15 --tier=db-f1-micro --region=$REGION
gcloud sql databases create mlflow --instance=mlflow-db
DB_PASS=$(openssl rand -base64 24 | tr -dc 'A-Za-z0-9')
gcloud sql users create mlflow --instance=mlflow-db --password="$DB_PASS"
printf %s "$DB_PASS" | gcloud secrets create mlflow-db-pass --data-file=-; unset DB_PASS
```
3. Server identity and roles
```bash
gcloud iam service-accounts create mlflow-server
gcloud projects add-iam-policy-binding $PROJECT_ID --member=serviceAccount:$SA --role=roles/cloudsql.client
gcloud secrets add-iam-policy-binding mlflow-db-pass --member=serviceAccount:$SA --role=roles/secretmanager.secretAccessor
gcloud storage buckets add-iam-policy-binding gs://$BUCKET --member=serviceAccount:$SA --role=roles/storage.objectAdmin
```
4. Let the GitHub service account deploy (needed by the workflow)
```bash
GH_SA=github-build@$PROJECT_ID.iam.gserviceaccount.com
gcloud projects add-iam-policy-binding $PROJECT_ID --member=serviceAccount:$GH_SA --role=roles/run.admin
gcloud iam service-accounts add-iam-policy-binding $SA --member=serviceAccount:$GH_SA --role=roles/iam.serviceAccountUser
```

## Deploying the server

GitHub -> Actions -> **mlflow-server** -> Run workflow.
- `force` off (default): checks whether the Cloud Run service exists; if it does, it skips; if not, it builds the
  image (tag = commit hash), pushes it and deploys.
- `force` on: rebuilds and redeploys, for example after changing anything in `mlflow_server/`.

The workflow does not create Cloud SQL, the bucket, the secret or the service account (steps 1-3 above). Giving CI
rights to create IAM and databases is too broad.

## Using it from code and jobs

- Set `MLFLOW_TRACKING_URI` to the Cloud Run URL (`gcloud run services describe mlflow-server --region=asia-south1 --format='value(status.url)'`).
- Every caller needs `roles/run.invoker` on `mlflow-server`: the forecast job identity and `github-build`.
- `app/tracking/tracker.py` fetches a Google ID token automatically for `https://` URIs.
- Forecast containers load weights with `MODEL_ID=gs://gen-lang-client-0630424939-ml/models/chronos-3/v1`
  (copied to /tmp at start by `app/pipeline/weights.py`). Their identity needs `roles/storage.objectViewer` on the bucket.

## Problems met during setup, and the fix

| Symptom | Cause | Fix |
|---|---|---|
| `huggingface-cli: command not found` | huggingface_hub 2.x renamed the command | use `hf download ...` |
| `PROJECT_ID: Must be specified`, `gs://` bucket errors | New Cloud Shell session, variables empty | set the variables first |
| Deploy: `Permission denied on secret ... compute@developer` | `$SA` was empty, so the default Compute account was used | set `SA`, re-run with `--service-account` |
| Container "failed to start and listen on PORT" | 4 MLflow workers on 1 CPU / 1 GiB were stopped before they finished starting | `--workers 1`, 2 GiB, 2 CPU, `--cpu-boost`, `--timeout=300` |
| MLflow warning "localhost-only" security middleware | Default host check rejects `*.run.app` | `--allowed-hosts` and `--cors-allowed-origins` in `entrypoint.sh` |
| `docker push` from Cloud Shell: `connection refused` | Cloud Shell network problem to one Google address; not permissions | build and push from GitHub Actions instead |
| Browser shows "Error: Forbidden" | Service is private | use `gcloud run services proxy` |
| Old images pile up in Artifact Registry | Cleanup policy only deletes versions older than 1 day, runs about daily | see the cleanup policy used for `forecast-model` |

## Costs (rough, check the Google pricing calculator)

Cloud SQL about $10-15 / month (always on) dominates. Cloud Run is billed per second of work, near zero when idle.
GCS, Secret Manager and registry storage cost cents.
