"""HTTP middleware stack of the API."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.observability.logs.request_id import REQUEST_ID_HEADER, RequestIDMiddleware


def register_middleware(app: FastAPI, allowed_origins: list[str]) -> None:
    """Add CORS and request IDs.

    Order matters: middleware added last runs first. ``RequestIDMiddleware`` is the
    outermost layer, so every log line and error response, including CORS rejections,
    carries the request ID.

    Args:
        app: The application.
        allowed_origins: Browser origins allowed to call the API (``ALLOWED_ORIGINS``).
            The March 2026 code allowed ``*``; the API has no cookies, but a fixed list
            still keeps other sites from using it as their backend.
    """
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.add_middleware(RequestIDMiddleware)
