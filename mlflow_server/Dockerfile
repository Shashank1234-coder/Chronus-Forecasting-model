FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8080
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY entrypoint.sh .
RUN useradd --create-home mlflow && chmod +x entrypoint.sh
USER mlflow
CMD ["./entrypoint.sh"]
