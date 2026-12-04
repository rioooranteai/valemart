"""Translate Pinecone SDK and gRPC exceptions into ``VectorIndexError`` subclasses.

The SDK raises different types depending on the transport (``grpc.RpcError`` for the gRPC
client, ``PineconeApiException`` with an HTTP ``status`` for REST, plain ``TimeoutError``
or connection errors from the network stack). Services must only see the three contract
errors, so the retry decision ("is this worth trying again?") is made here, once.
"""

from __future__ import annotations

from app.tools.vector_index.base import (
    VectorIndexError,
    VectorIndexRequestError,
    VectorIndexTimeout,
    VectorIndexUnavailable,
)

# gRPC status code names (grpc.StatusCode.<NAME>.name), grouped by meaning.
_GRPC_TIMEOUT = {"DEADLINE_EXCEEDED"}
_GRPC_UNAVAILABLE = {"UNAVAILABLE", "RESOURCE_EXHAUSTED", "INTERNAL", "UNKNOWN", "ABORTED"}


def translate(exc: BaseException, action: str) -> VectorIndexError:
    """Map an exception raised by the Pinecone SDK to the contract error it means.

    Args:
        exc: The original exception.
        action: What was being done, for the message (``"query fashion-text-1024"``).

    Returns:
        The contract error to raise (``raise translate(exc, ...) from exc``).
    """
    if isinstance(exc, VectorIndexError):
        return exc
    message = f"Pinecone {action} failed: {type(exc).__name__}: {exc}"

    grpc_code = _grpc_code_name(exc)
    if grpc_code in _GRPC_TIMEOUT or isinstance(exc, TimeoutError):
        return VectorIndexTimeout(message)
    if grpc_code in _GRPC_UNAVAILABLE or isinstance(exc, ConnectionError):
        return VectorIndexUnavailable(message)
    if grpc_code is not None:
        return VectorIndexRequestError(message)  # INVALID_ARGUMENT, NOT_FOUND, ...

    status = getattr(exc, "status", None)
    if isinstance(status, int):
        if status == 429 or status >= 500:
            return VectorIndexUnavailable(message)
        if 400 <= status < 500:
            return VectorIndexRequestError(message)
    # Unknown failure: treat as transient, so the user is told to retry rather than
    # that their request was wrong.
    return VectorIndexUnavailable(message)


def _grpc_code_name(exc: BaseException) -> str | None:
    code_fn = getattr(exc, "code", None)
    if not callable(code_fn):
        return None
    try:
        code = code_fn()
    except Exception:  # noqa: BLE001 — not a gRPC error after all; fall through to other checks
        return None
    return getattr(code, "name", None)
