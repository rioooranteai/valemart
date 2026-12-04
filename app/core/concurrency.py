"""The application's thread pool for retrieval work.

Encoding (PyTorch) and Pinecone calls are blocking. A combined photo + words search runs
the photo branch and the text branch at the same time on this pool, so the slower branch
sets the latency instead of the sum of both.

The old code created a module-level ``ThreadPoolExecutor`` that was never shut down and
could not be replaced in tests. ``ModelExecutor`` is created and closed by the
composition root (``app/bootstrap``) and handed to the services that need it.

GPU memory is not bounded here: each encoder serialises its own forward passes with a
lock (see ``app/tools/encoders``), so two requests never run the same model at once.

Layer rule: standard library plus ``app.core.errors`` only.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import ParamSpec, TypeVar

from app.core.errors import ServiceNotReady

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


class ModelExecutor:
    """A named, bounded thread pool with an explicit lifecycle.

    Thread-safety: ``submit`` may be called from any thread (FastAPI runs synchronous
    endpoints in its own thread pool). After ``shutdown`` every ``submit`` raises
    ``ServiceNotReady`` instead of the bare ``RuntimeError`` of ``ThreadPoolExecutor``.

    Args:
        max_workers: Upper bound of threads running retrieval work at once.
        name: Thread name prefix, visible in thread dumps and profilers.
    """

    def __init__(self, max_workers: int, name: str = "retrieval") -> None:
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=name)
        self._name = name
        self._closed = False

    def submit(self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> Future[R]:
        """Schedule ``fn(*args, **kwargs)`` on the pool.

        Args:
            fn: The blocking callable to run.
            *args: Positional arguments for ``fn``.
            **kwargs: Keyword arguments for ``fn``.

        Returns:
            A future holding ``fn``'s result or exception.

        Raises:
            ServiceNotReady: If the executor has been shut down (application stopping).
        """
        if self._closed:
            raise ServiceNotReady()
        try:
            return self._pool.submit(fn, *args, **kwargs)
        except RuntimeError as exc:  # shut down between the check and the submit
            raise ServiceNotReady() from exc

    def shutdown(self, wait: bool = True) -> None:
        """Stop accepting work and release the threads.

        Idempotent: calling it twice is harmless.

        Args:
            wait: Block until running tasks finish (True on a normal shutdown).
        """
        if self._closed:
            return
        self._closed = True
        self._pool.shutdown(wait=wait, cancel_futures=True)
        logger.info("Executor '%s' shut down.", self._name)
