"""ASGI entry point: ``uv run uvicorn app.main:app``."""

from app.app_factory import create_app
from app.core.config import app_config
from app.core.observability.logs.setup import configure_logging

configure_logging(app_config.LOG_FORMAT)
app = create_app()
