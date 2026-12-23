# MLflow server + model weights on Google Cloud (one-time setup, run in Cloud Shell)

Layout: one bucket `gs://$BUCKET` with two folders: `models/` (Chronos-3 weights, read by the forecast containers)
and `mlflow/` (MLflow artifacts). MLflow metadata (runs, metrics, tags) lives in Cloud SQL Postgres.
No secrets in Git: the DB password is generated here and kept in Secret Manager.

```bash
PROJECT_ID=gen-lang-client-0630424939; REGION=asia-south1; BUCKET=$PROJECT_ID-ml
gcloud config set project $PROJECT_ID
gcloud services enable sqladmin.googleapis.com run.googleapis.com secretmanager.googleapis.com storage.googleapis.com
```

## 1. Bucket and Chronos-3 weights
```bash
gcloud storage buckets create gs://$BUCKET --location=$REGION --uniform-bucket-level-access
pip install -q huggingface_hub && hf download amazon/chronos-3 --local-dir chronos-3
gcloud storage cp -r chronos-3/* gs://$BUCKET/models/chronos-3/v1/
```
Then set `MODEL_ID=gs://$BUCKET/models/chronos-3/v1` on the forecast service and job. The container copies the
files to /tmp at start (`app/pipeline/weights.py`). A new weights version = a new folder (`v2`) and a new MODEL_ID.

## 2. Cloud SQL (MLflow metadata)
```bash
gcloud sql instances create mlflow-db --database-version=POSTGRES_15 --tier=db-f1-micro --region=$REGION
gcloud sql databases create mlflow --instance=mlflow-db
DB_PASS=$(openssl rand -base64 24 | tr -dc 'A-Za-z0-9')
gcloud sql users create mlflow --instance=mlflow-db --password="$DB_PASS"
printf %s "$DB_PASS" | gcloud secrets create mlflow-db-pass --data-file=-
unset DB_PASS
```

## 3. Service account for the MLflow server
```bash
gcloud iam service-accounts create mlflow-server
SA=mlflow-server@$PROJECT_ID.iam.gserviceaccount.com
gcloud projects add-iam-policy-binding $PROJECT_ID --member=serviceAccount:$SA --role=roles/cloudsql.client
gcloud secrets add-iam-policy-binding mlflow-db-pass --member=serviceAccount:$SA --role=roles/secretmanager.secretAccessor
gcloud storage buckets add-iam-policy-binding gs://$BUCKET --member=serviceAccount:$SA --role=roles/storage.objectAdmin
```

## 4. Build, push and deploy the server (private: needs a Google ID token)
```bash
git clone https://github.com/Shashank1234-coder/Chronus-Forecasting-model.git && cd Chronus-Forecasting-model
gcloud auth configure-docker $REGION-docker.pkg.dev --quiet
IMG=$REGION-docker.pkg.dev/$PROJECT_ID/forecast-model/mlflow-server:2
docker build -t $IMG mlflow_server && docker push $IMG
gcloud run deploy mlflow-server --image=$IMG --region=$REGION --service-account=$SA --no-allow-unauthenticated \
  --add-cloudsql-instances=$PROJECT_ID:$REGION:mlflow-db --min-instances=0 --max-instances=1 --memory=2Gi --cpu=2 --cpu-boost --timeout=300 \
  --set-env-vars=DB_USER=mlflow,DB_NAME=mlflow,INSTANCE_CONNECTION_NAME=$PROJECT_ID:$REGION:mlflow-db,ARTIFACT_ROOT=gs://$BUCKET/mlflow \
  --set-secrets=DB_PASS=mlflow-db-pass:latest
```
If the first request returns "invalid host header", the server's host check is rejecting the run.app name;
send the log and we add the allowed-hosts setting.

## 5. Who may use what (later steps)
- Forecast service/job identity: `roles/storage.objectViewer` on the bucket (weights) and `roles/run.invoker` on `mlflow-server`.
- GitHub service account `github-build` (to log backtests from CI): `roles/run.invoker` on `mlflow-server`.
- Open the UI: `gcloud run services proxy mlflow-server --region=$REGION` then http://localhost:8080
