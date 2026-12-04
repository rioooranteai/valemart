"""``create_app``: build the FastAPI application.

Production (``app.main``) calls it without arguments: the container is built at startup.
Tests pass a container built from fake tools, so the whole HTTP stack (middleware,
validation, error handlers, routers) runs without models or network.
"""

from __future__ import annotations

from fastapi import FastAPI

from app.api.error_handlers import register_exception_handlers
from app.api.router import register_routers
from app.bootstrap.container import Container
from app.bootstrap.lifespan import make_lifespan
from app.core.config import app_config, secrets
from app.core.middleware import register_middleware

API_VERSION = "3.0.0"


def create_app(container: Container | None = None) -> FastAPI:
    """Build the application.

    Args:
        container: A ready container (tests); None builds the production one at startup.

    Returns:
        The application, with middleware, error handlers and routers registered.
    """
    docs = app_config.API_DOCS_ENABLED
    app = FastAPI(
        title="Vale Mart API",
        description="Multimodal fashion search: words, photos, or both.",
        version=API_VERSION,
        lifespan=make_lifespan(container),
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    register_middleware(app, secrets.cors_origins)
    register_exception_handlers(app)
    register_routers(app, app_config.API_PREFIX)
    return app
