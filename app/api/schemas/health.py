"""Health responses."""

from __future__ import annotations

from pydantic import BaseModel

from app.services.health.service import CatalogStats, Readiness
from app.tools.encoders.base import EncoderInfo
from app.tools.vector_index.base import IndexStats


class Liveness(BaseModel):
    """The process is up."""

    status: str = "ok"


class CheckOut(BaseModel):
    """One readiness check."""

    name: str
    ok: bool
    detail: str = ""


class ReadinessOut(BaseModel):
    """Readiness of every dependency."""

    ready: bool
    checks: list[CheckOut]

    @classmethod
    def from_domain(cls, readiness: Readiness) -> ReadinessOut:
        """Build from ``Readiness``."""
        return cls(
            ready=readiness.ready,
            checks=[CheckOut(name=c.name, ok=c.ok, detail=c.detail) for c in readiness.checks],
        )


class IndexOut(BaseModel):
    """One vector index."""

    name: str
    dimension: int
    total_vectors: int


class ModelOut(BaseModel):
    """One loaded model."""

    model: str
    device: str
    dim: int


class StatsOut(BaseModel):
    """What the API serves."""

    image_index: IndexOut
    text_index: IndexOut
    image_files: int
    image_encoder: ModelOut
    text_encoder: ModelOut
    reranker: str

    @classmethod
    def from_domain(cls, stats: CatalogStats) -> StatsOut:
        """Build from ``CatalogStats``."""

        def index(s: IndexStats) -> IndexOut:
            return IndexOut(name=s.name, dimension=s.dimension, total_vectors=s.total_vectors)

        def model(i: EncoderInfo) -> ModelOut:
            return ModelOut(model=i.model, device=i.device, dim=i.dim)

        return cls(
            image_index=index(stats.image_index),
            text_index=index(stats.text_index),
            image_files=stats.image_files,
            image_encoder=model(stats.image_encoder),
            text_encoder=model(stats.text_encoder),
            reranker=stats.reranker,
        )
