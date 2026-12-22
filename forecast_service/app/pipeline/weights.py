"""Resolve MODEL_ID to a local folder. A `gs://bucket/prefix` id is downloaded once per container start."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

log = logging.getLogger("forecast.weights")
_DONE = ".download_complete"


def resolve_model_path(model_id: str, cache_dir: str = "/tmp/models", client=None) -> str:
    """Hugging Face ids and local folders are returned unchanged; gs:// folders are copied to `cache_dir`."""
    if not model_id.startswith("gs://"):
        return model_id
    bucket_name, _, prefix = model_id[len("gs://"):].partition("/")
    prefix = prefix.strip("/")
    target = Path(cache_dir) / hashlib.sha1(model_id.encode()).hexdigest()[:12]
    if (target / _DONE).exists():
        return str(target)
    if client is None:
        from google.cloud import storage
        client = storage.Client()
    n = 0
    for blob in client.list_blobs(bucket_name, prefix=prefix + "/" if prefix else None):
        rel = blob.name[len(prefix):].lstrip("/") if prefix else blob.name
        if not rel or blob.name.endswith("/"):
            continue
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(dest))
        n += 1
    if n == 0:
        raise FileNotFoundError(f"no model files found under {model_id}")
    (target / _DONE).write_text("ok")
    log.info("downloaded %d files from %s to %s", n, model_id, target)
    return str(target)
