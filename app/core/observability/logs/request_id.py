"""One request ID per HTTP request.

The ID is taken from the incoming ``X-Request-ID`` header when it is safe (letters,
digits, ``_`` and ``-``, at most 64 characters) and generated otherwise. It is:

- stored in ``request.state.request_id`` and in a contextvar,
- added to every log line by ``logs.setup.ContextFilter``,
- returned to the client in the ``X-Request-ID`` response header and in every error
  body, so a user report can be matched to the server log.

The middleware also opens a fresh log context per request (``logs.context``).
"""

from __future__ import annotations

import re
import uuid
from contextvars import ContextVar

from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.observability.logs import context as log_context

REQUEST_ID_HEADER = "X-Request-ID"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def get_request_id() -> str | None:
    """Return the ID of the request being handled, or None outside a request."""
    return _request_id_var.get()


def request_id_from(request: Request) -> str | None:
    """Return the request ID from ``request.state``.

    Exception handlers run after the contextvar may have been reset; the copy in
    ``request.state`` is still there.

    Args:
        request: The Starlette/FastAPI request.

    Returns:
        The request ID, or None if the middleware did not run.
    """
    return getattr(request.state, "request_id", None) or get_request_id()


def _new_request_id() -> str:
    return uuid.uuid4().hex[:12]


class RequestIDMiddleware:
    """Pure ASGI middleware that assigns the request ID (see the module docstring).

    Written as raw ASGI rather than ``BaseHTTPMiddleware`` so it does not buffer or wrap
    the response body, and so the contextvar is visible to every inner layer.

    Args:
        app: The wrapped ASGI application.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI call; non-HTTP scopes (lifespan) pass through untouched."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = None
        for name, value in scope.get("headers", []):
            if name.lower() == REQUEST_ID_HEADER.lower().encode():
                incoming = value.decode("latin-1")
                break
        rid = incoming if incoming and _SAFE_ID.match(incoming) else _new_request_id()

        scope.setdefault("state", {})["request_id"] = rid
        token = _request_id_var.set(rid)
        ctx_token = log_context.start_request()

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                if REQUEST_ID_HEADER not in headers:
                    headers.append(REQUEST_ID_HEADER, rid)
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            log_context.end_request(ctx_token)
            _request_id_var.reset(token)
