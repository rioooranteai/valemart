"""Run each model once at startup.

The first forward pass of a PyTorch model is much slower than the next ones (CUDA
kernels are selected and compiled, memory is allocated). Paying that cost at startup keeps
it out of the first user's search.
"""

from __future__ import annotations

import logging

from PIL import Image

from app.bootstrap.tools import Tools
from app.core.timing import timed

logger = logging.getLogger(__name__)


def warm_up(tools: Tools) -> None:
    """Encode one blank photo and one short text.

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
    except Exception:  # noqa: BLE001 - warm-up must never stop the startup
        logger.exception("Model warm-up failed; the first request will be slower.")
