FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf \
    PORT=8080 \
    GIT_PYTHON_REFRESH=quiet

WORKDIR /srv

# CPU-only torch first (much smaller than the default CUDA wheel);
# the torch>=2.2 line in requirements.txt is then already satisfied.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN grep -viE '^(pytest|httpx)' requirements.txt > runtime-requirements.txt \
    && pip install -r runtime-requirements.txt

COPY app ./app
COPY scripts ./scripts

RUN useradd --create-home appuser
USER appuser

# Model weights are NOT baked in: downloaded at startup (PRELOAD_MODEL=true).
# One worker so the model is loaded only once per instance.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
