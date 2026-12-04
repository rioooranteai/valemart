"""``LocalReranker``: ``BaseReranker`` running a cross-encoder on this machine.

The default model, ``BAAI/bge-reranker-v2-m3``, is the same model Pinecone hosts as
``bge-reranker-v2-m3``, so switching provider keeps the ranking quality while removing the
network round trip and Pinecone's monthly rerank quota (500 calls on the free plan). The
price is GPU memory: about 1.1 GB in fp16 next to SigLIP 2 and BGE-M3.

Scores: the model outputs one logit per (query, text) pair; it is passed through a sigmoid,
as Pinecone does for this model, so scores fall in 0..1 for either provider.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any

import torch

from app.tools.reranker.base import BaseReranker, RerankError, RerankHit

logger = logging.getLogger(__name__)


class LocalReranker(BaseReranker):
    """A Hugging Face cross-encoder used as a reranker.

    Construct it with ``LocalReranker.load(...)``; the constructor takes an already loaded
    model and tokenizer so tests can pass light fakes.

    Thread-safety: ``rerank`` holds a lock for the forward passes (one GPU, one model).

    Args:
        model: A loaded ``AutoModelForSequenceClassification`` in eval mode, on ``device``.
        tokenizer: Its tokenizer.
        model_name: Model identifier, for logs and the health endpoint.
        device: ``cuda`` or ``cpu``; inputs are moved there.
        max_tokens: Truncation length of one (query, text) pair, in tokens.
        batch_size: Pairs per forward pass; bounds GPU memory for 50 candidates.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_name: str,
        device: str,
        max_tokens: int,
        batch_size: int,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._model_name = model_name
        self._device = device
        self._max_tokens = max_tokens
        self._batch_size = max(1, batch_size)
        self._lock = threading.Lock()

    @classmethod
    def load(
        cls, model_name: str, device: str, max_tokens: int, batch_size: int, fp16: bool
    ) -> LocalReranker:
        """Download (first run) and load the cross-encoder onto ``device``.

        Args:
            model_name: Hugging Face model ID, e.g. ``BAAI/bge-reranker-v2-m3``.
            device: ``cuda`` or ``cpu``.
            max_tokens: Truncation length of one pair, in tokens.
            batch_size: Pairs per forward pass.
            fp16: Half precision weights; ignored on CPU.

        Returns:
            A ready reranker.

        Raises:
            RerankError: If the model or tokenizer cannot be loaded.
        """
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dtype = torch.float16 if fp16 and device == "cuda" else torch.float32
        logger.info("Loading %s on %s (%s)...", model_name, device, dtype)
        try:
            model = (
                AutoModelForSequenceClassification.from_pretrained(
                    model_name, dtype=dtype, low_cpu_mem_usage=True
                )
                .to(device)
                .eval()
            )
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        except Exception as exc:
            raise RerankError(f"Could not load {model_name}: {exc}") from exc
        # Never truncate beyond what the model's position embeddings allow (512 for many
        # cross-encoders); tokenizers without a limit report a huge sentinel value.
        model_limit = int(getattr(tokenizer, "model_max_length", 0) or 0)
        if 0 < model_limit < 100_000:
            max_tokens = min(max_tokens, model_limit)
        return cls(
            model,
            tokenizer,
            model_name=model_name,
            device=device,
            max_tokens=max_tokens,
            batch_size=batch_size,
        )

    @property
    def model(self) -> str:
        """Model identifier with the device, e.g. ``BAAI/bge-reranker-v2-m3 (local, cuda)``."""
        return f"{self._model_name} (local, {self._device})"

    def warm_up(self) -> None:
        """Run one tiny pair so the first search does not pay for CUDA initialisation."""
        self.rerank("warm up", ["warm up"], top_n=1)

    def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[RerankHit]:
        """Score candidate texts against a query (see ``BaseReranker.rerank``)."""
        if not documents:
            return []
        scores: list[float] = []
        with self._lock:
            try:
                with torch.inference_mode():
                    for start in range(0, len(documents), self._batch_size):
                        batch = [str(text) for text in documents[start : start + self._batch_size]]
                        inputs = self._tokenizer(
                            [query] * len(batch),
                            batch,
                            padding=True,
                            truncation=True,
                            max_length=self._max_tokens,
                            return_tensors="pt",
                        )
                        inputs = {name: tensor.to(self._device) for name, tensor in inputs.items()}
                        logits = self._model(**inputs).logits.view(-1).float()
                        scores.extend(torch.sigmoid(logits).tolist())
            except Exception as exc:
                raise RerankError(f"Local rerank ({self._model_name}) failed: {exc}") from exc
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]
        return [RerankHit(index=i, score=scores[i]) for i in order]
