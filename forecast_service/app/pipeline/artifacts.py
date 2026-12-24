"""Read and write the files that pass between stages. `gs://bucket/path` goes to Google Cloud Storage; anything else is a
local path (tests, development). No directory listing is used, so object-level IAM conditions work."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd


def join(base: str, name: str) -> str:
    return base.rstrip("/") + "/" + name


def _gcs(uri: str):
    from google.cloud import storage
    bucket, _, name = uri[len("gs://"):].partition("/")
    return storage.Client().bucket(bucket).blob(name)


def write_bytes(uri: str, data: bytes) -> None:
    if uri.startswith("gs://"):
        _gcs(uri).upload_from_string(data)
    else:
        p = Path(uri)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def read_bytes(uri: str) -> bytes:
    return _gcs(uri).download_as_bytes() if uri.startswith("gs://") else Path(uri).read_bytes()


def write_parquet(df: pd.DataFrame, uri: str) -> None:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    write_bytes(uri, buf.getvalue())


def read_parquet(uri: str) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(read_bytes(uri)))


def write_json(obj: dict, uri: str) -> None:
    write_bytes(uri, json.dumps(obj, indent=2, default=str).encode())


def read_json(uri: str) -> dict:
    return json.loads(read_bytes(uri))
