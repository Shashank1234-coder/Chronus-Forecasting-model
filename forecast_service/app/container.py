"""Wires settings, data source, store, model and job manager together. Tests build their own Container with fakes."""
from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.data.source import DataSource, make_source
from app.data.store import Store, make_store
from app.pipeline.model import ChronosForecaster, Forecaster
from app.services.jobs import JobManager


@dataclass
class Container:
    settings: Settings
    source: DataSource
    store: Store
    forecaster: Forecaster
    jobs: JobManager


def build_container(settings: Settings | None = None, source=None, store=None, forecaster=None) -> Container:
    s = settings or get_settings()
    source = source or make_source(s)
    store = store or make_store(s)
    forecaster = forecaster or ChronosForecaster(s)
    store.ensure()
    return Container(s, source, store, forecaster, JobManager(s, store, source, forecaster))
