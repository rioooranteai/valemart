"""Vale Mart error contract.

Services and tools raise these exceptions; ``app/api/error_handlers.py`` turns every one
of them into the same response shape::

    {"error": {"code": "...", "message": "...", "request_id": "...", "retryable": false}}

The ``message`` is written for the end user and never contains technical details
(exception text, stack traces, upstream responses); those go to the log only.

Layer rule: this module imports nothing from FastAPI or the rest of the application,
so services can raise these errors without knowing about HTTP. ``http_status`` is a
plain integer hint read by the API layer.
"""

from __future__ import annotations

from typing import Any


class ValemartError(Exception):
    """Base of every domain error. Subclasses set the default code and HTTP status.

    Attributes:
        code: Stable, machine-readable error code (``UPPER_SNAKE_CASE``). Clients may
            branch on it; never rename an existing code.
        http_status: HTTP status the API layer responds with.
        retryable: Whether the same request may succeed when sent again later.
        message: Safe, user-facing description.
        details: Optional structured context for the client (never secrets or internals).
    """

    code: str = "INTERNAL_ERROR"
    http_status: int = 500
    retryable: bool = False
    default_message: str = "Something went wrong on our side."

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        retryable: bool | None = None,
    ) -> None:
        """Create the error.

        Args:
            message: User-facing message; defaults to the class ``default_message``.
            code: Overrides the class ``code`` for a more specific case
                (e.g. ``IMAGE_TOO_LARGE`` instead of ``PAYLOAD_TOO_LARGE``).
            details: Structured, client-safe context.
            retryable: Overrides the class default.
        """
        self.message = message or self.default_message
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable
        self.details = details or {}
        super().__init__(self.message)


class ValidationError(ValemartError):
    """The request is well-formed but its values are not acceptable."""

    code = "VALIDATION_ERROR"
    http_status = 400
    default_message = "Invalid request."


class NotFoundError(ValemartError):
    """The requested product, image or resource does not exist."""

    code = "NOT_FOUND"
    http_status = 404
    default_message = "Not found."


class PayloadTooLarge(ValemartError):
    """An upload exceeds a size limit."""

    code = "PAYLOAD_TOO_LARGE"
    http_status = 413
    default_message = "The upload exceeds the size limit."


class UnsupportedMediaType(ValemartError):
    """An upload is not one of the accepted file types."""

    code = "UNSUPPORTED_MEDIA_TYPE"
    http_status = 415
    default_message = "Unsupported file format."


class UpstreamError(ValemartError):
    """A dependency (Pinecone, the reranker) failed or is unreachable."""

    code = "UPSTREAM_UNAVAILABLE"
    http_status = 503
    retryable = True
    default_message = "Search is unavailable right now. Try again shortly."


class UpstreamTimeout(ValemartError):
    """A dependency did not answer in time."""

    code = "UPSTREAM_TIMEOUT"
    http_status = 504
    retryable = True
    default_message = "The search took too long and was stopped. Try again."


class ServiceNotReady(ValemartError):
    """The application is still starting (models loading) or shutting down."""

    code = "SERVICE_NOT_READY"
    http_status = 503
    retryable = True
    default_message = "Vale Mart is starting up. Try again in a few seconds."


class InternalError(ValemartError):
    """An unexpected failure inside Vale Mart itself."""

    code = "INTERNAL_ERROR"
    http_status = 500
