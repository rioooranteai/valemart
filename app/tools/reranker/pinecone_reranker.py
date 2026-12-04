"""``PineconeReranker``: ``BaseReranker`` over the Pinecone Inference rerank API.

Pinecone hosts several rerank models (``pinecone-rerank-v0``, ``bge-reranker-v2-m3``,
...); the model is a constructor argument, set from ``AppConfig.RERANK_MODEL``.
See https://docs.pinecone.io/guides/search/rerank-results.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from app.tools.reranker.base import BaseReranker, RerankError, RerankHit

logger = logging.getLogger(__name__)


class PineconeReranker(BaseReranker):
    """Pinecone-hosted reranker.

    Thread-safety: the Pinecone REST client is safe to share between threads.

    Args:
        client: A ``pinecone.Pinecone`` client (REST); its ``inference.rerank`` is used.
        model: Rerank model name.
    """

    def __init__(self, client: Any, model: str) -> None:
        self._client = client
        self._model = model

    @property
    def model(self) -> str:
        """Rerank model name."""
        return self._model

    def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[RerankHit]:
        """Score candidate texts against a query (see ``BaseReranker.rerank``)."""
        if not documents:
            return []
        try:
            response = self._client.inference.rerank(
                model=self._model,
                query=query,
                documents=[{"text": text} for text in documents],
                rank_fields=["text"],
                top_n=min(top_n, len(documents)),
                # The texts are already on our side; not sending them back saves bandwidth.
                return_documents=False,
                # Long product texts are cut at the end rather than rejected.
                parameters={"truncate": "END"},
            )
        except Exception as exc:
            raise RerankError(f"Pinecone rerank ({self._model}) failed: {exc}") from exc
        return [RerankHit(index=int(item.index), score=float(item.score)) for item in response.data]
