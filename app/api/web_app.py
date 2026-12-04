"""Serve the static web app (``web-app/``) at ``/`` from the API process.

Same origin for pages and API: no CORS round trips, and the pages can call the default
``/api/v1``. Mounted after the API routers, so ``/api/...``, ``/docs`` and
``/openapi.json`` keep precedence.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)


def mount_web_app(app: FastAPI, directory: Path | None) -> bool:
    """Mount the web app when its folder exists.

    Args:
        app: The application (routers already registered).
        directory: The web app folder; None or a missing folder serves the API only.

    Returns:
        Whether it was mounted.
    """
    if directory is None or not (directory / "index.html").is_file():
        logger.info("Web app not served (no index.html in %s).", directory)
        return False
    app.mount("/", StaticFiles(directory=directory, html=True), name="web-app")
    return True
