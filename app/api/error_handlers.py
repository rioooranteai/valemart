"""Turn every exception into the same JSON error response.

Shape (also documented in ``app.core.errors``)::

    {"error": {"code": "...", "message": "...", "request_id": "...", "retryable": false,
               "details": {...}}}

``details`` is present only when there are details. The ``X-Request-ID`` header is set on
every error response so a user report can be matched to the log.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.errors import InternalError, ValemartError
from app.core.observability.logs.request_id import REQUEST_ID_HEADER, request_id_from

logger = logging.getLogger(__name__)


def error_body(
    code: str,
    message: str,
    request_id: str | None,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the error response body.

    Args:
        code: Machine-readable error code.
        message: User-facing message.
        request_id: The request ID, if any.
        retryable: Whether retrying the same request may succeed.
        details: Optional client-safe context.

    Returns:
        ``{"error": {...}}``.
    """
    body: dict[str, Any] = {
        "code": code,
        "message": message,
        "request_id": request_id,
        "retryable": retryable,
    }
    if details:
        body["details"] = details
    return {"error": body}


def _response(request: Request, status: int, body: dict[str, Any]) -> JSONResponse:
    rid = request_id_from(request)
    headers = {REQUEST_ID_HEADER: rid} if rid else None
    return JSONResponse(status_code=status, content=body, headers=headers)


async def _valemart_error(request: Request, exc: ValemartError) -> JSONResponse:
    rid = request_id_from(request)
    if exc.retryable:
        # Expected outages (upstream down or slow): the cause was logged where it
        # happened (services/upstream.py); a traceback here would only repeat it.
        logger.warning("%s (%s): %s", exc.code, rid, exc.message)
    elif exc.http_status >= 500:
        logger.error("%s (%s): %s", exc.code, rid, exc.message, exc_info=exc)
    else:
        logger.info("%s (%s): %s", exc.code, rid, exc.message)
    return _response(
        request, exc.http_status, error_body(exc.code, exc.message, rid, exc.retryable, exc.details)
    )


async def _http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "The request could not be processed."
    body = error_body(f"HTTP_{exc.status_code}", message, request_id_from(request))
    return _response(request, exc.status_code, body)


async def _request_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
    fields = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", "")} for e in exc.errors()]
    body = error_body(
        "VALIDATION_ERROR",
        "Invalid request data.",
        request_id_from(request),
        details={"fields": fields},
    )
    return _response(request, 422, body)


async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    rid = request_id_from(request)
    logger.error("Unhandled error (%s)", rid, exc_info=exc)
    body = error_body(InternalError.code, InternalError.default_message, rid)
    return _response(request, 500, body)


def register_exception_handlers(app: FastAPI) -> None:
    """Install the handlers on the application.

    Args:
        app: The application.
    """
    app.add_exception_handler(ValemartError, _valemart_error)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, _http_exception)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, _request_validation)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, _unhandled)
