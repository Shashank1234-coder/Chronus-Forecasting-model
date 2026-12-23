#!/bin/sh
# Settings come from Cloud Run environment variables / secrets. Nothing secret is stored in Git.
#   DB_USER, DB_NAME, INSTANCE_CONNECTION_NAME (project:region:instance)   - plain env vars
#   DB_PASS                                                                - from Secret Manager
#   ARTIFACT_ROOT                                                          - gs://<bucket>/mlflow
set -eu
exec mlflow server \
  --host 0.0.0.0 --port "${PORT}" --workers 1 \
  --allowed-hosts "*.run.app,localhost,127.0.0.1" \
  --cors-allowed-origins "https://*.run.app,http://localhost:*,http://127.0.0.1:*,https://*.cloudshell.dev" \
  --backend-store-uri "postgresql+psycopg2://${DB_USER}:${DB_PASS}@/${DB_NAME}?host=/cloudsql/${INSTANCE_CONNECTION_NAME}" \
  --artifacts-destination "${ARTIFACT_ROOT}" \
  --serve-artifacts
