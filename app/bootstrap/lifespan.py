"""FastAPI lifespan: build the container at startup, close it at shutdown."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI

from app.bootstrap.container import Container
from app.bootstrap.services import build_container
from app.bootstrap.tools import build_tools
from app.bootstrap.warmup import prefill_new_in, warm_up
from app.core.config import app_config, infra, secrets, validate_required_config

logger = logging.getLogger(__name__)


def _build_production_container() -> Container:
    validate_required_config(secrets)
    tools = build_tools(app_config, secrets, infra)
    warm_up(tools)
    container = build_container(tools, app_config)
    prefill_new_in(container)
    return container


def make_lifespan(
    container: Container | None = None,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """Return the lifespan for an app.

    Args:
        container: A ready container (tests). When None, the production container is
            built at startup: config validated, models loaded and warmed up, indexes
            connected. Building runs in a worker thread so the event loop stays free.

    Returns:
        A lifespan function for ``FastAPI(lifespan=...)``. It publishes the container on
        ``app.state.container`` and closes it at shutdown, including a container passed in.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        built = container or await asyncio.to_thread(_build_production_container)
        app.state.container = built
        logger.info("Vale Mart API is ready.")
        try:
            yield
        finally:
            built.close()

    return lifespan
