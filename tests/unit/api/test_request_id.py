from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from app.api.request_id import REQUEST_ID_HEADER, RequestIDMiddleware
from app.core.observability.logs.request_id import get_request_id


def _client() -> TestClient:
    async def endpoint(request):
        return PlainTextResponse(get_request_id() or "")

    app = Starlette(routes=[Route("/", endpoint)])
    return TestClient(RequestIDMiddleware(app))


def test_middleware_generates_a_request_id_and_returns_it():
    response = _client().get("/")
    assert response.headers[REQUEST_ID_HEADER] == response.text
    assert len(response.text) == 12


def test_middleware_keeps_a_safe_incoming_id_and_replaces_an_unsafe_one():
    client = _client()
    assert client.get("/", headers={REQUEST_ID_HEADER: "trace-42"}).text == "trace-42"
    unsafe = client.get("/", headers={REQUEST_ID_HEADER: "bad id!"}).text
    assert unsafe != "bad id!" and len(unsafe) == 12
