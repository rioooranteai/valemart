"""SigLIP 2 image encoder (``BaseImageEncoder`` implementation).

Produces the 768-dim photo vectors stored in the ``fashion-image-768`` index. The
computation is identical to the March 2026 code (``embedding/siglip2_pytorch.py``) so
query vectors stay comparable with the vectors already in Pinecone:
``get_image_features`` → ``pooler_output`` when present → L2-normalised, in fp32.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any

import torch
from PIL import Image

from app.tools.encoders.base import (
    BaseImageEncoder,
    EncoderError,
    EncoderInfo,
    Vector,
    check_dimensions,
)
from app.tools.encoders.torch_utils import l2_normalize, release_cuda_cache, to_vectors

logger = logging.getLogger(__name__)



def drop_text_tower(model: Any) -> Any:
    """Remove SigLIP's text tower, which photo encoding never runs.

    ``get_image_features`` calls only ``vision_model``, so the image vectors are unchanged.
    The text tower holds the 256k-token vocabulary: about 1 GB of fp32 weights that would
    otherwise sit on a 4 GB laptop GPU next to BGE-M3 and a local reranker.

    Args:
        model: A loaded SigLIP 2 model (``vision_model`` and ``text_model``).

    Returns:
        The same model, without ``text_model``.
    """
    if getattr(model, "text_model", None) is not None:
        model.text_model = None
    return model

class SigLIP2ImageEncoder(BaseImageEncoder):
    """SigLIP 2 vision tower wrapped as an image encoder.

    Construct it with ``SigLIP2ImageEncoder.load(...)``; the constructor takes an already
    loaded model and processor so tests can pass light fakes.

    Thread-safety: ``encode`` holds a lock for the whole forward pass, so concurrent
    requests queue for the model instead of competing for GPU memory.

    Args:
        model: A loaded ``transformers`` SigLIP 2 model in eval mode, on ``device``.
        processor: Its ``AutoProcessor`` (resizing, normalisation).
        model_name: Model identifier, for logs and errors.
        device: ``cuda`` or ``cpu``; inputs are moved there.
        dim: Expected output dimension (768 for the base model).
        batch_size: Images per forward pass.
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        model_name: str,
        device: str,
        dim: int,
        batch_size: int,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self._model = model
        self._processor = processor
        self._info = EncoderInfo(model=model_name, device=device, dim=dim)
        self._batch_size = batch_size
        self._lock = threading.Lock()

    @classmethod
    def load(cls, model_name: str, device: str, dim: int, batch_size: int) -> SigLIP2ImageEncoder:
        """Download (first run) and load the model and processor onto ``device``.

        Args:
            model_name: Hugging Face model ID, e.g. ``google/siglip2-base-patch16-256``.
            device: ``cuda`` or ``cpu``.
            dim: Expected output dimension.
            batch_size: Images per forward pass.

        Returns:
            A ready encoder.

        Raises:
            EncoderError: If the model or processor cannot be loaded.
        """
        from transformers import AutoModel, AutoProcessor

        logger.info("Loading %s on %s...", model_name, device)
        try:
            model = drop_text_tower(AutoModel.from_pretrained(model_name)).to(device).eval()
            processor = AutoProcessor.from_pretrained(model_name)
        except Exception as exc:
            raise EncoderError(f"Could not load {model_name}: {exc}") from exc
        return cls(
            model, processor, model_name=model_name, device=device, dim=dim, batch_size=batch_size
        )

    @property
    def info(self) -> EncoderInfo:
        """Model, device and output dimension."""
        return self._info

    def encode(self, images: Sequence[Image.Image]) -> list[Vector]:
        """Encode RGB images into L2-normalised 768-dim vectors.

        Args:
            images: One or more RGB images.

        Returns:
            One vector per image, in input order.

        Raises:
            EncoderError: If the forward pass fails or the dimension is wrong.
        """
        if not images:
            return []
        vectors: list[Vector] = []
        with self._lock:
            try:
                for start in range(0, len(images), self._batch_size):
                    vectors.extend(self._encode_batch(images[start : start + self._batch_size]))
            except EncoderError:
                raise
            except Exception as exc:
                raise EncoderError(f"{self._info.model} failed to encode images: {exc}") from exc
            finally:
                release_cuda_cache()
        check_dimensions(vectors, self._info.dim, self._info.model)
        return vectors

    @torch.no_grad()
    def _encode_batch(self, batch: Sequence[Image.Image]) -> list[Vector]:
        inputs = self._processor(images=list(batch), return_tensors="pt").to(self._info.device)
        outputs = self._model.get_image_features(**inputs)
        # transformers 5 returns a ModelOutput with pooler_output; older versions a tensor.
        embeddings = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        return to_vectors(l2_normalize(embeddings))
