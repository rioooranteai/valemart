import pytest

from app.api.dependencies import get_upload_limits
from app.api.image_upload import UploadLimits
from tests.unit.api.conftest import PREFIX, jpeg


def post(client, content, content_type="image/jpeg"):
    return client.post(f"{PREFIX}/search/image", files={"file": ("x", content, content_type)})


@pytest.fixture
def small_limits(client):
    client.app.dependency_overrides[get_upload_limits] = lambda: UploadLimits(
        max_bytes=2_000, allowed_types=("image/jpeg",), max_pixels=100
    )
    yield
    client.app.dependency_overrides.clear()


def test_wrong_type(client):
    response = post(client, b"GIF89a", "image/gif")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_IMAGE_TYPE"


@pytest.mark.parametrize("content", [b"not an image", b""])
def test_unreadable_or_empty(client, content):
    response = post(client, content)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_IMAGE"


def test_too_many_bytes(client, small_limits):
    response = post(client, b"\xff" * 3_000)
    assert response.status_code == 413 and response.json()["error"]["code"] == "IMAGE_TOO_LARGE"


def test_too_many_pixels(client, small_limits):
    response = post(client, jpeg(size=(20, 20)))  # 400 px > 100, small file
    assert response.status_code == 413 and response.json()["error"]["code"] == "IMAGE_TOO_LARGE"


def test_content_type_parameters_are_ignored(client):
    assert post(client, jpeg(), "image/JPEG; charset=binary").status_code == 200
