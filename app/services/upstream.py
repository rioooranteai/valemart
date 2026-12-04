"""Translate tool failures into domain errors, in one place for every service.

Tools raise their contract errors (``VectorIndexError``, ``EncoderError``, ...). Services
wrap tool calls in ``upstream_errors()`` so the API layer only ever sees
``app.core.errors`` exceptions, each with a safe user message and a retry hint. The
technical message of the original error is logged here, with the request ID.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager

from app.core.errors import InternalError, UpstreamError, UpstreamTimeout
from app.tools.encoders.base import EncoderError
from app.tools.image_store.base import ImageStoreError
from app.tools.reranker.base import RerankError
from app.tools.vector_index.base import (
    VectorIndexError,
    VectorIndexRequestError,
    VectorIndexTimeout,
)

logger = logging.getLogger(__name__)


@contextmanager
def upstream_errors(action: str) -> Generator[None]:
    """Run a block of tool calls and translate tool errors into domain errors.

    Mapping:

    - ``VectorIndexTimeout``        → ``UpstreamTimeout`` (504, retryable)
    - ``VectorIndexRequestError``   → ``InternalError`` (500): our request was wrong
    - other ``VectorIndexError``    → ``UpstreamError`` (503, retryable)
    - ``RerankError``               → ``UpstreamError`` (503, retryable)
    - ``EncoderError``, ``ImageStoreError`` → ``InternalError`` (500)

    Args:
        action: What the block does, for the log line (``"text search"``).

    Yields:
        Nothing; exceptions raised inside the block are translated on the way out.

    Raises:
        UpstreamTimeout: See the mapping.
        UpstreamError: See the mapping.
        InternalError: See the mapping.
    """
    try:
        yield
    except VectorIndexTimeout as exc:
        logger.warning("%s: vector index timed out: %s", action, exc)
        raise UpstreamTimeout() from exc
    except VectorIndexRequestError as exc:
        logger.error("%s: vector index rejected the request: %s", action, exc)
        raise InternalError() from exc
    except (VectorIndexError, RerankError) as exc:
        logger.warning("%s: upstream unavailable: %s", action, exc)
        raise UpstreamError() from exc
    except (EncoderError, ImageStoreError) as exc:
        logger.error("%s: %s", action, exc, exc_info=exc)
        raise InternalError() from exc
