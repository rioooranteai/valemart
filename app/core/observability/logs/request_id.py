"""The ID of the request being handled, for the log lines written while handling it.

The HTTP layer assigns the ID (``app.api.request_id.RequestIDMiddleware``) and binds it
here; ``logs.setup.ContextFilter`` reads it into every log line. This module knows
nothing about HTTP, so any layer may log with the ID.
"""

from __future__ import annotations

from contextvars import ContextVar, Token

_request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def get_request_id() -> str | None:
    """Return the ID of the request being handled, or None outside a request."""
    return _request_id_var.get()


def bind_request_id(request_id: str) -> Token[str | None]:
    """Make ``request_id`` the current request's ID.

    Args:
        request_id: The ID chosen by the HTTP layer.

    Returns:
        A token for ``reset_request_id`` when the request ends.
    """
    return _request_id_var.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    """Restore the ID that was current before ``bind_request_id``.

    Args:
        token: The token ``bind_request_id`` returned.
    """
    _request_id_var.reset(token)
