"""``create_app``: build the FastAPI application.

Production (``app.main``) calls it without arguments: the container is built at startup.
Tests pass a container built from fake tools, so the whole HTTP stack (middleware,
validation, error handlers, routers) runs without models or network.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from app.api.error_handlers import register_exception_handlers
from app.api.router import register_routers
from app.api.web_app import mount_web_app
from app.bootstrap.container import Container
from app.bootstrap.lifespan import make_lifespan
from app.core.config import app_config, infra, secrets
from app.core.middleware import register_middleware

API_VERSION = "3.0.0"


_DEFAULT = object()


def create_app(
    container: Container | None = None, web_app_dir: Path | None | object = _DEFAULT
) -> FastAPI:
    """Build the application.

    Args:
        container: A ready container (tests); None builds the production one at startup.
        web_app_dir: Static web app to serve at ``/``; defaults to ``Infra.WEB_APP_DIR``,
            None serves the API only.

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
    mount_web_app(app, infra.WEB_APP_DIR if web_app_dir is _DEFAULT else web_app_dir)  # type: ignore[arg-type]
    return app
