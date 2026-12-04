import pytest

from app.tools.vector_index.base import VectorIndexUnavailable
from tests.unit.api.conftest import PREFIX


def test_product_detail(client):
    body = client.get(f"{PREFIX}/products/0222222002").json()
    assert body["name"] == "Ribbed beanie" and body["colour"] == "Grey"
    assert body["has_image"] is True and body["product_group"] == ""


@pytest.mark.parametrize(("pid", "status", "code"), [("0999999001", 404, "PRODUCT_NOT_FOUND"), ("12", 400, "INVALID_PRODUCT_ID")])
def test_product_errors(client, pid, status, code):
    response = client.get(f"{PREFIX}/products/{pid}")
    assert response.status_code == status and response.json()["error"]["code"] == code


@pytest.mark.parametrize("source", ["image", "text"])
def test_recommendations(client, source):
    params = {"top_k": 3, "source": source}
    body = client.get(f"{PREFIX}/products/0222222001/recommendations", params=params).json()
    assert body["source"] == source and body["count"] == 3
    # Neither the product nor its other colourway (0222222002).
    assert not {"0222222001", "0222222002"} & {r["product"]["product_id"] for r in body["results"]}


def test_recommendations_reject_an_unknown_source(client):
    response = client.get(f"{PREFIX}/products/0222222001/recommendations", params={"source": "audio"})
    assert response.status_code == 422


def test_new_in(client):
    body = client.get(f"{PREFIX}/products", params={"limit": 3}).json()
    assert body["count"] == 3
    assert [r["product_id"] for r in body["results"]] == ["0444444001", "0333333001", "0222222002"]
    women = client.get(f"{PREFIX}/products", params={"department": "women"}).json()
    assert [r["product_id"] for r in women["results"]] == ["0111586001"]


def test_departments(client):
    body = client.get(f"{PREFIX}/departments").json()
    assert [d["slug"] for d in body] == ["women", "men", "teens", "kids", "sport"]


def test_image_served_with_cache_headers(client, monkeypatch, tmp_path, fake_tools):
    from app.tools.image_store.base import StoredImage

    file = tmp_path / "0111586001.jpg"
    file.write_bytes(b"\xff\xd8jpeg")
    monkeypatch.setattr(fake_tools.image_store, "find", lambda pid: StoredImage(file, "image/jpeg") if pid == "0111586001" else None)
    response = client.get(f"{PREFIX}/images/0111586001")
    assert response.status_code == 200 and response.content == b"\xff\xd8jpeg"
    assert response.headers["content-type"] == "image/jpeg"
    assert "immutable" in response.headers["cache-control"]


@pytest.mark.parametrize("path", ["0999999001", "..%2F..%2F.env", "..%5C..%5C.env"])
def test_missing_or_malicious_image_is_404(client, path):
    assert client.get(f"{PREFIX}/images/{path}").status_code == 404


def test_health(client, tools):
    assert client.get(f"{PREFIX}/health/live").json() == {"status": "ok"}
    assert client.get(f"{PREFIX}/health/ready").status_code == 200
    stats = client.get(f"{PREFIX}/health/stats").json()
    assert stats["image_index"]["total_vectors"] == 5 and stats["reranker"] == "fake-rerank"
    tools["image_index"].fail_with = VectorIndexUnavailable("down")
    response = client.get(f"{PREFIX}/health/ready")
    assert response.status_code == 503 and response.json()["ready"] is False


def test_cors_allows_configured_origin_only(client):
    headers = {"Origin": "http://localhost:8000", "Access-Control-Request-Method": "POST"}
    allowed = client.options(f"{PREFIX}/search/text", headers=headers)
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8000"
    denied = client.options(f"{PREFIX}/search/text", headers={**headers, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in denied.headers


def test_unknown_route_uses_the_error_shape(client):
    response = client.get(f"{PREFIX}/nope")
    assert response.status_code == 404 and response.json()["error"]["code"] == "HTTP_404"


def test_container_closed_on_shutdown(fake_tools):
    from fastapi.testclient import TestClient

    from app.app_factory import create_app
    from app.bootstrap.services import build_container
    from app.core.config import AppConfig
    from app.core.errors import ServiceNotReady

    container = build_container(fake_tools, AppConfig())
    with TestClient(create_app(container)):
        pass
    with pytest.raises(ServiceNotReady):
        container.executor.submit(print)


def test_web_app_is_served_at_root_without_shadowing_the_api(fake_tools, tmp_path):
    from fastapi.testclient import TestClient

    from app.app_factory import create_app
    from app.bootstrap.services import build_container
    from app.core.config import AppConfig

    (tmp_path / "index.html").write_text("<h1>Vale Mart</h1>", encoding="utf-8")
    app = create_app(build_container(fake_tools, AppConfig()), web_app_dir=tmp_path)
    with TestClient(app) as client:
        assert client.get("/").text == "<h1>Vale Mart</h1>"
        assert client.get(f"{PREFIX}/health/live").json() == {"status": "ok"}
        assert client.get("/missing.js").status_code == 404


def test_api_only_without_a_web_app(fake_tools, tmp_path):
    from fastapi.testclient import TestClient

    from app.app_factory import create_app
    from app.bootstrap.services import build_container
    from app.core.config import AppConfig

    app = create_app(build_container(fake_tools, AppConfig()), web_app_dir=tmp_path / "none")
    with TestClient(app) as client:
        assert client.get("/").status_code == 404
