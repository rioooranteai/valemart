"""The real app (middleware, validation, handlers, routers) over a fake-tool container."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.app_factory import create_app
from app.bootstrap.services import build_container
from app.bootstrap.tools import Tools
from app.core.config import AppConfig

PREFIX = AppConfig().API_PREFIX


@pytest.fixture
def fake_tools(tools):
    return Tools(**tools)


@pytest.fixture
def client(fake_tools):
    app = create_app(build_container(fake_tools, AppConfig()))
    with TestClient(app) as test_client:
        yield test_client


def jpeg(product_photo: Image.Image | None = None, size=(4, 4)) -> bytes:
    buffer = io.BytesIO()
    (product_photo or Image.new("RGB", size, "red")).save(buffer, "JPEG")
    return buffer.getvalue()
