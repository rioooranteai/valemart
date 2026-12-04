import io

from PIL import Image

from tests.unit.api.conftest import PREFIX, jpeg
from tests.unit.conftest import photo


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def test_text_search(client):
    response = client.post(f"{PREFIX}/search/text", json={"query": "black ribbed beanie", "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "text" and body["count"] == 2 and body["reranked"] is True
    first = body["results"][0]
    assert first["product"]["product_id"] == "0222222001"
    assert first["product"]["image_url"] == f"{PREFIX}/images/0222222001"
    assert first["sources"] == ["text"] and first["image_score"] is None
    assert response.headers["X-Request-ID"]


def test_text_search_department_filter(client):
    body = client.post(f"{PREFIX}/search/text", json={"query": "black", "department": "sport"}).json()
    assert [r["product"]["department"] for r in body["results"]] == ["Sport"]


def test_domain_validation_error_shape(client):
    response = client.post(f"{PREFIX}/search/text", json={"query": "hoodie", "department": "pets"},
                           headers={"X-Request-ID": "req-123"})
    assert response.status_code == 400
    assert response.json() == {"error": {"code": "UNKNOWN_DEPARTMENT", "message": "Unknown department.",
                                         "request_id": "req-123", "retryable": False}}


def test_schema_validation_error_shape(client):
    response = client.post(f"{PREFIX}/search/text", json={"top_k": 3})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR" and error["details"]["fields"][0]["loc"] == ["body", "query"]


def test_upstream_failure_is_retryable_503(client, tools):
    from app.tools.vector_index.base import VectorIndexUnavailable

    tools["text_index"].fail_with = VectorIndexUnavailable("down")
    response = client.post(f"{PREFIX}/search/text", json={"query": "hoodie"})
    assert response.status_code == 503
    assert response.json()["error"]["retryable"] is True
    assert "down" not in response.text  # technical detail stays in the log


def test_image_search(client):
    files = {"file": ("hoodie.png", png(photo("0333333001")), "image/png")}
    response = client.post(f"{PREFIX}/search/image", files=files, data={"top_k": "3"})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "image" and body["count"] == 3
    assert body["results"][0]["product"]["product_id"] == "0333333001"


def test_hybrid_search(client):
    files = {"file": ("hoodie.png", png(photo("0333333001")), "image/png")}
    data = {"text_query": "black ribbed beanie", "image_weight": "0.5", "top_k": "5"}
    body = client.post(f"{PREFIX}/search/image", files=files, data=data).json()
    assert body["mode"] == "hybrid"
    assert {"image", "text", "fusion", "total"} <= set(body["timings_ms"])
    assert any(r["sources"] == ["image", "text"] for r in body["results"])


def test_hybrid_rejects_out_of_range_weight(client):
    files = {"file": ("a.jpg", jpeg(), "image/jpeg")}
    response = client.post(f"{PREFIX}/search/image", files=files, data={"text_query": "x", "image_weight": "2"})
    assert response.status_code == 422


def test_text_search_rerank_switch(client, tools):
    body = client.post(f"{PREFIX}/search/text", json={"query": "black beanie", "rerank": False}).json()
    assert body["reranked"] is False and tools["reranker"].calls == []


def test_image_search_without_words_stays_photo_only(client):
    files = {"file": ("a.png", png(photo("0333333001")), "image/png")}
    body = client.post(f"{PREFIX}/search/image", files=files, data={"text_query": "  "}).json()
    assert body["mode"] == "image"


def test_hybrid_has_no_endpoint_of_its_own(client):
    files = {"file": ("a.jpg", jpeg(), "image/jpeg")}
    response = client.post(f"{PREFIX}/search/hybrid", files=files, data={"query": "x"})
    assert response.status_code in (404, 405)  # 405: the web app is mounted at /
