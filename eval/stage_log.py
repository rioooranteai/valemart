"""Collect the per-stage timings the app already logs (``app.core.timing.timed``).

Every ``timed`` block logs a record with a ``duration_ms`` field and the stage name as its
first argument. ``StageLog`` attaches to the app loggers at DEBUG level and keeps those
records, so a profiler can read the stages of one search without changing app code.
Searches are profiled one at a time, so the records between ``clear()`` and ``take()``
belong to that search, including stages that ran on worker threads.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager

_LOGGERS = ("app.services.search.retrieval",)


class StageLog(logging.Handler):
    """A logging handler that keeps ``(stage, duration_ms)`` pairs."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self._records: list[tuple[str, float]] = []
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        """Keep timing records; ignore everything else."""
        duration = getattr(record, "duration_ms", None)
        if duration is not None and record.args:
            with self._lock:
                self._records.append((str(record.args[0]), float(duration)))

    def clear(self) -> None:
        """Forget the records collected so far."""
        with self._lock:
            self._records.clear()

    def take(self) -> dict[str, float]:
        """Return the stages since the last ``clear`` (summed per stage name) and clear."""
        with self._lock:
            stages: dict[str, float] = {}
            for stage, duration in self._records:
                stages[stage] = stages.get(stage, 0.0) + duration
            self._records.clear()
        return stages


@contextmanager
def capture() -> Iterator[StageLog]:
    """Attach a ``StageLog`` to the app's timing loggers for the duration of the block."""
    handler = StageLog()
    saved = []
    for name in _LOGGERS:
        logger = logging.getLogger(name)
        saved.append((logger, logger.level, logger.propagate))
        logger.setLevel(logging.DEBUG)
        logger.propagate = False  # keep DEBUG timing lines out of the console
        logger.addHandler(handler)
    try:
        yield handler
    finally:
        for logger, level, propagate in saved:
            logger.removeHandler(handler)
            logger.setLevel(level)
            logger.propagate = propagate
