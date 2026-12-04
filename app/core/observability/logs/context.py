"""Log context fields per request.

Fields bound here (for example ``search_mode`` or ``product_id``) are written into every
log line of the current request by ``logs.setup.ContextFilter``, so one search can be
followed across the API, service and tool layers.

Two ways to set fields:

- ``bind_request(**fields)`` updates the current request's dict *in place*. Use it from
  synchronous FastAPI dependencies and endpoints, which run in a worker thread: a
  contextvar ``set`` made in that thread would not be seen by the rest of the request,
  but a change to the shared dict is.
- ``scoped(**fields)`` applies fields to a ``with`` block only and then restores the
  previous ones. Use it for work outside a request (scripts, startup).

Layer rule: standard library only.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any

_log_context: ContextVar[dict[str, Any] | None] = ContextVar("log_context", default=None)


def current() -> dict[str, Any]:
    """Return a copy of the context fields currently set (empty outside a context)."""
    ctx = _log_context.get()
    return dict(ctx) if ctx else {}


def start_request() -> Token[dict[str, Any] | None]:
    """Open a fresh, empty context for one HTTP request.

    Called by ``RequestIDMiddleware``; pair every call with ``end_request``.

    Returns:
        The token that restores the previous context.
    """
    return _log_context.set({})


def end_request(token: Token[dict[str, Any] | None]) -> None:
    """Close the context opened by ``start_request``.

    Args:
        token: The value ``start_request`` returned.
    """
    _log_context.reset(token)


def bind_request(**fields: Any) -> None:
    """Add fields to the rest of the current request (see the module docstring).

    ``None`` values are ignored, so optional fields can be passed unconditionally.

    Args:
        **fields: Field names and values, e.g. ``search_mode="hybrid"``.
    """
    clean = {key: value for key, value in fields.items() if value is not None}
    ctx = _log_context.get()
    if ctx is None:
        _log_context.set(clean)
    else:
        ctx.update(clean)


@contextmanager
def scoped(**fields: Any) -> Iterator[None]:
    """Apply fields inside a ``with`` block only.

    Args:
        **fields: Field names and values; ``None`` values are ignored.

    Yields:
        Nothing; the fields are active for the duration of the block.
    """
    merged = {**current(), **{key: value for key, value in fields.items() if value is not None}}
    token = _log_context.set(merged)
    try:
        yield
    finally:
        _log_context.reset(token)
