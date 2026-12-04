"""BGE-M3 text encoder (``BaseTextEncoder`` implementation).

Produces the 1024-dim text vectors stored in the ``fashion-text-1024`` index and the query
vectors searched against it. The computation is identical to the March 2026 code
(``embedding/bge_m3_pytorch.py``): tokenise with padding and truncation, mean of the last
hidden state over every position, L2-normalised in the model's dtype (fp16 on GPU).

Note on pooling: the official BGE-M3 dense embedding is the [CLS] token, not the mean.
The mean is kept because the vectors already in Pinecone must be matched; whether they
were built with the same pooling is checked by the parity test
(``tests/integration/test_parity.py``) before anything is changed here.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any

import torch

from app.tools.encoders.base import (
    BaseTextEncoder,
    EncoderError,
    EncoderInfo,
    Vector,
    check_dimensions,
)
from app.tools.encoders.torch_utils import l2_normalize, release_cuda_cache, to_vectors

logger = logging.getLogger(__name__)


class BGEM3TextEncoder(BaseTextEncoder):
    """BGE-M3 wrapped as a text encoder.

    Construct it with ``BGEM3TextEncoder.load(...)``; the constructor takes an already
    loaded model and tokenizer so tests can pass light fakes.

    Thread-safety: ``encode`` holds a lock for the whole forward pass.

    Args:
        model: A loaded ``transformers`` BGE-M3 model in eval mode, on ``device``.
        tokenizer: Its tokenizer.
        model_name: Model identifier, for logs and errors.
        device: ``cuda`` or ``cpu``; inputs are moved there.
        dim: Expected output dimension (1024).
        max_tokens: Truncation length in tokens.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_name: str,
        device: str,
        dim: int,
        max_tokens: int,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._info = EncoderInfo(model=model_name, device=device, dim=dim)
        self._max_tokens = max_tokens
        self._lock = threading.Lock()

    @classmethod
    def load(
        cls, model_name: str, device: str, dim: int, max_tokens: int, fp16: bool
    ) -> BGEM3TextEncoder:
        """Download (first run) and load the model and tokenizer onto ``device``.

        Args:
            model_name: Hugging Face model ID, e.g. ``BAAI/bge-m3``.
            device: ``cuda`` or ``cpu``.
            dim: Expected output dimension.
            max_tokens: Truncation length in tokens.
            fp16: Load the weights in half precision. Ignored on CPU, where fp16 matrix
                multiplication is slow or unsupported.

        Returns:
            A ready encoder.

        Raises:
            EncoderError: If the model or tokenizer cannot be loaded.
        """
        from transformers import AutoModel, AutoTokenizer

        dtype = torch.float16 if fp16 and device == "cuda" else torch.float32
        logger.info("Loading %s on %s (%s)...", model_name, device, dtype)
        try:
            model = (
                AutoModel.from_pretrained(model_name, torch_dtype=dtype, low_cpu_mem_usage=True)
                .to(device)
                .eval()
            )
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as exc:
            raise EncoderError(f"Could not load {model_name}: {exc}") from exc
        return cls(
            model, tokenizer, model_name=model_name, device=device, dim=dim, max_tokens=max_tokens
        )

    @property
    def info(self) -> EncoderInfo:
        """Model, device and output dimension."""
        return self._info

    def encode(self, texts: Sequence[str]) -> list[Vector]:
        """Encode texts into L2-normalised 1024-dim vectors.

        Args:
            texts: One or more non-empty strings.

        Returns:
            One vector per text, in input order.

        Raises:
            EncoderError: If the forward pass fails or the dimension is wrong.
        """
        if not texts:
            return []
        with self._lock:
            try:
                vectors = self._encode_batch(texts)
            except Exception as exc:
                raise EncoderError(f"{self._info.model} failed to encode text: {exc}") from exc
            finally:
                release_cuda_cache()
        check_dimensions(vectors, self._info.dim, self._info.model)
        return vectors

    @torch.no_grad()
    def _encode_batch(self, texts: Sequence[str]) -> list[Vector]:
        inputs = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=self._max_tokens,
        )
        inputs = {name: tensor.to(self._info.device) for name, tensor in inputs.items()}
        outputs = self._model(**inputs)
        # Mean over every position, padding included: matches the March 2026 code (see the
        # module docstring). For a single query there is no padding.
        embeddings = outputs.last_hidden_state.mean(dim=1)
        return to_vectors(l2_normalize(embeddings))
