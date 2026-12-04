"""Startup warm-up: run each model once, and prefill the "New in" cache.

The first forward pass of a PyTorch model is much slower than the next ones (CUDA
kernels are selected and compiled, memory is allocated). Paying that cost at startup keeps
it out of the first user's search.
"""

from __future__ import annotations

import logging

from PIL import Image

from app.bootstrap.container import Container
from app.bootstrap.tools import Tools
from app.core.timing import timed
from app.services.product.catalog import DEPARTMENTS

logger = logging.getLogger(__name__)


def warm_up(tools: Tools) -> None:
    """Encode one blank photo and one short text, and warm up a local reranker.

    A failure is logged, not raised: the models are loaded, and a real request will
    report its own error if something is wrong.

    Args:
        tools: The loaded tools.
    """
    try:
        with timed("warmup.image_encoder", logger, logging.INFO):
            tools.image_encoder.encode_one(Image.new("RGB", (256, 256), "white"))
        with timed("warmup.text_encoder", logger, logging.INFO):
            tools.text_encoder.encode_one("warm up")
        with timed("warmup.reranker", logger, logging.INFO):
            tools.reranker.warm_up()
    except Exception:  # noqa: BLE001 - warm-up must never stop the startup
        logger.exception("Model warm-up failed; the first request will be slower.")


def prefill_new_in(container: Container) -> None:
    """Fill the "New in" cache for the store and every department, in the background.

    Each answer walks the catalogue's newest IDs in Pinecone (2 to 7 s, measured), so the
    first visitor of a department would wait for it. The work is queued on the container's
    executor and returns at once; failures are logged, and the request then fills the cache
    itself.

    Args:
        container: The built container.
    """

    def fill(department: str | None) -> None:
        try:
            container.new_in.latest(department=department)
        except Exception:  # noqa: BLE001 - background prefill must never raise
            logger.warning("Prefilling New in (%s) failed.", department or "all", exc_info=True)

    for department in (None, *(d.slug for d in DEPARTMENTS)):
        container.executor.submit(fill, department)
