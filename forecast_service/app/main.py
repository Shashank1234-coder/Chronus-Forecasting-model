"""FastAPI app.  Run:  uvicorn app.main:app --host 0.0.0.0 --port 8080   (one worker; see README)."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.container import Container, build_container

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(container: Container | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = container or build_container()
        if app.state.container.settings.preload_model:
            app.state.container.forecaster.load()                              # first request is then not slow
        yield
        app.state.container.jobs.shutdown()

    app = FastAPI(title="Customer x product-family forecast (Chronos-3)", version="1.0.0", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
