"""Mount every feature router under the API prefix."""

from __future__ import annotations

from fastapi import APIRouter, FastAPI

from app.api.routers import catalog, health, images, products, search


def register_routers(app: FastAPI, prefix: str) -> None:
    """Include every router.

    Args:
        app: The application.
        prefix: Version prefix of every path (``/api/v1``).
    """
    api = APIRouter(prefix=prefix)
    for module in (search, products, catalog, images, health):
        api.include_router(module.router)
    app.include_router(api)
