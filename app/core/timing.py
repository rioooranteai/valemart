"""Stage timing for logs.

``timed("stage")`` replaces the hand-written ``time.perf_counter()`` pairs of the old
search engine: it measures a block, logs one line with ``duration_ms`` as a structured
field (so JSON logs can be aggregated per stage), and exposes the elapsed time to the
caller for results that report their own latency.

Layer rule: standard library only.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

_default_logger = logging.getLogger(__name__)


@dataclass
class Stopwatch:
    """Elapsed time of one ``timed`` block.

    Attributes:
        stage: Name of the measured stage, as written in the log.
        seconds: Wall-clock duration; set when the block exits (0.0 while running).
    """

    stage: str
    seconds: float = 0.0

    @property
    def ms(self) -> float:
        """The duration in milliseconds, rounded to 0.1 ms."""
        return round(self.seconds * 1000, 1)


@contextmanager
def timed(
    stage: str,
    logger: logging.Logger | None = None,
    level: int = logging.DEBUG,
) -> Iterator[Stopwatch]:
    """Measure the wall-clock time of a ``with`` block and log it.

    The duration is logged even when the block raises, so a slow failure is visible.

    Args:
        stage: Short stage name, e.g. ``"text.encode"`` or ``"image.query"``.
        logger: Logger to write to; defaults to this module's logger.
        level: Log level of the timing line. DEBUG by default: per-stage timings are
            noisy in production, the per-request total is logged at INFO by callers.

    Yields:
        A ``Stopwatch`` whose ``seconds`` is filled in when the block exits.

    Example:
        >>> with timed("image.encode") as watch:
        ...     vector = encoder.encode([image])
        >>> watch.ms
        41.7
    """
    watch = Stopwatch(stage)
    start = time.perf_counter()
    try:
        yield watch
    finally:
        watch.seconds = time.perf_counter() - start
        (logger or _default_logger).log(
            level, "%s took %.1f ms", stage, watch.ms, extra={"duration_ms": watch.ms}
        )
