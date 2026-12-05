"""Vale Mart application configuration.

Three sources, each with one job:

- ``Secrets``   The ONLY class that reads ``.env``: credentials and security policy
                (the Pinecone API key, which browser origins may call the API).
- ``Infra``     Values that differ per machine (data folder, model device). Read from
                OS environment variables only (set by docker-compose), NEVER from
                ``.env``. The defaults work for a local checkout.
- ``AppConfig`` Every other value (providers, models, index names, search limits,
                timeouts) as constants in code. Cannot be overridden through the
                environment, so a deployment behaves exactly as the code says.

Layer rule: this module imports nothing from the rest of the application.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = PROJECT_ROOT / ".env"


class Secrets(BaseSettings):
    """Credentials and security policy, read from ``.env`` (and the OS environment).

    Attributes:
        PINECONE_API_KEY: Key for the Pinecone project that holds both indexes.
        ALLOWED_ORIGINS: Comma-separated browser origins allowed by CORS.
    """

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    PINECONE_API_KEY: str = ""
    ALLOWED_ORIGINS: str = "http://localhost:8000,http://127.0.0.1:8000"

    @property
    def cors_origins(self) -> list[str]:
        """The allowed origins as a list, blanks removed."""
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]

    def missing_required(self) -> list[str]:
        """Return the names of required settings that are still empty.

        Returns:
            Setting names in declaration order; empty when the configuration is complete.
        """
        required = ("PINECONE_API_KEY",)
        return [name for name in required if not str(getattr(self, name)).strip()]


class Infra(BaseSettings):
    """Per-machine infrastructure values, read from OS environment variables only.

    Attributes:
        DATA_DIR: Root folder for local data (product images, index-building inputs).
        IMAGE_DIR: Folder with one ``<product_id>.jpg`` per indexed product. Defaults to
            ``DATA_DIR/hm/images`` when unset.
        MODEL_DEVICE: ``auto`` (CUDA when available, else CPU), ``cuda`` or ``cpu``.
        RERANKER_PROVIDER: ``pinecone`` (hosted: no local memory, but a network round trip
            and a monthly quota) or ``local`` (the same model on ``MODEL_DEVICE``: ~1.1 GB
            of GPU memory in fp16, no quota). Per machine, because it depends on the GPU.
        VECTOR_INDEX_PROVIDER: ``pinecone`` (the hosted indexes) or ``local`` (an exact copy
            searched in memory, built with ``devtools.build_index``; no network, no quota).
        LOCAL_INDEX_DIR: Folder of the local indexes. Defaults to ``DATA_DIR/local_index``.
        WEB_APP_DIR: Static web app served at ``/``; unset or missing serves the API only.
    """

    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    DATA_DIR: Path = PROJECT_ROOT / "data"
    IMAGE_DIR: Path | None = None
    MODEL_DEVICE: str = "auto"
    RERANKER_PROVIDER: Literal["pinecone", "local"] = "pinecone"
    VECTOR_INDEX_PROVIDER: Literal["pinecone", "local"] = "pinecone"
    LOCAL_INDEX_DIR: Path | None = None
    WEB_APP_DIR: Path | None = PROJECT_ROOT / "web-app"

    @field_validator("RERANKER_PROVIDER", "VECTOR_INDEX_PROVIDER", mode="before")
    @classmethod
    def _lower_case(cls, value: object) -> object:
        # ``LOCAL`` and ``local`` mean the same; anything else fails at startup.
        return value.strip().lower() if isinstance(value, str) else value

    @property
    def image_dir(self) -> Path:
        """The product image folder, falling back to ``DATA_DIR/hm/images``."""
        return self.IMAGE_DIR or self.DATA_DIR / "hm" / "images"

    @property
    def local_index_dir(self) -> Path:
        """The local index folder, falling back to ``DATA_DIR/local_index``."""
        return self.LOCAL_INDEX_DIR or self.DATA_DIR / "local_index"


@dataclass(frozen=True)
class AppConfig:
    """Application constants. Change them here, in code, not through the environment."""

    # ── Tool providers (app/tools/factory.py picks the implementation) ─────────
    IMAGE_ENCODER_PROVIDER: str = "siglip2"
    TEXT_ENCODER_PROVIDER: str = "bge_m3"
    # The vector index and reranker providers are per machine: Infra.VECTOR_INDEX_PROVIDER
    # and Infra.RERANKER_PROVIDER.
    IMAGE_STORE_PROVIDER: str = "local"

    # ── Image encoder: SigLIP 2 ───────────────────────────────────────────────
    SIGLIP_MODEL_NAME: str = "google/siglip2-base-patch16-256"
    IMAGE_EMBEDDING_DIM: int = 768
    # Images per forward pass. 24 fits a 4 GB laptop GPU next to BGE-M3 in fp16.
    IMAGE_BATCH_SIZE: int = 24

    # ── Text encoder: BGE-M3 ──────────────────────────────────────────────────
    BGE_M3_MODEL_NAME: str = "BAAI/bge-m3"
    TEXT_EMBEDDING_DIM: int = 1024
    # BGE-M3's own limit. Catalogue texts are far shorter; queries shorter still.
    TEXT_MAX_TOKENS: int = 8192
    # fp16 halves BGE-M3's memory (~1.1 GB instead of ~2.2 GB); needed on a 4 GB GPU.
    TEXT_ENCODER_FP16: bool = True

    # ── Vector indexes ────────────────────────────────────────────────────────
    # Index names: the Pinecone index, or the folder under LOCAL_INDEX_DIR for the local one.
    IMAGE_INDEX_NAME: str = "fashion-image-768"
    TEXT_INDEX_NAME: str = "fashion-text-1024"
    # Pinecone only:
    PINECONE_NAMESPACE: str = "Fashion Product"
    # REST API version for the calls made with httpx (list / fetch).
    PINECONE_REST_API_VERSION: str = "2025-04"
    # Seconds per Pinecone REST call before it counts as failed.
    PINECONE_TIMEOUT: float = 10.0

    # ── Reranker ──────────────────────────────────────────────────────────────
    # Pinecone-hosted model. No local GPU memory; ~0.5 s for 50 texts (median, 2026-12-04);
    # the free plan allows 500 rerank calls a month.
    RERANK_MODEL: str = "bge-reranker-v2-m3"
    # The same model, run locally (RERANKER_PROVIDER=local).
    LOCAL_RERANK_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"
    # Truncation of one (query, product text) pair; Pinecone's limit for this model.
    LOCAL_RERANK_MAX_TOKENS: int = 1024
    # Pairs per forward pass: 50 candidates in 4 passes, within a 4 GB laptop GPU.
    LOCAL_RERANK_BATCH_SIZE: int = 16
    LOCAL_RERANK_FP16: bool = True

    # ── Search ────────────────────────────────────────────────────────────────
    # Candidates taken from the image index before ranking/fusion.
    IMAGE_CANDIDATES: int = 50
    # Candidates taken from the text index and sent to the reranker.
    TEXT_CANDIDATES: int = 50
    # Reciprocal Rank Fusion damping constant (Cormack et al., 2009).
    RRF_K: int = 60
    # One store grid: 3 rows of 8.
    DEFAULT_TOP_K: int = 24
    MAX_TOP_K: int = 50
    # A result list shows at most this many colourways of one design (product_code), so
    # one jacket in six colours does not fill the grid.
    MAX_COLOURWAYS_PER_DESIGN: int = 2
    # Weight of the photo in photo + words search: 0 = words only, 1 = photo only.
    DEFAULT_IMAGE_WEIGHT: float = 0.5
    # Products per recommendation row on a product page.
    DEFAULT_RECOMMENDATIONS: int = 5
    # A row of five shows five different designs (as on the portfolio's product page).
    MAX_COLOURWAYS_PER_RECOMMENDATION: int = 1
    # Longest accepted text query, in characters.
    MAX_QUERY_CHARS: int = 500

    # ── Photo upload ──────────────────────────────────────────────────────────
    UPLOAD_MAX_MB: int = 10
    UPLOAD_ALLOWED_TYPES: tuple[str, ...] = ("image/jpeg", "image/png", "image/webp")
    # Decompression-bomb guard: a 10 MB file may still decode to a huge bitmap.
    UPLOAD_MAX_PIXELS: int = 40_000_000

    # ── Concurrency ───────────────────────────────────────────────────────────
    # Threads that run retrieval work (encoding + Pinecone calls) in parallel, e.g. the
    # photo and the text branch of a combined search. Each encoder still runs one forward
    # pass at a time (its own lock), so this bounds network concurrency, not GPU memory.
    MODEL_WORKERS: int = 4

    # ── API ───────────────────────────────────────────────────────────────────
    API_PREFIX: str = "/api/v1"
    API_DOCS_ENABLED: bool = True

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_FORMAT: str = "auto"  # "auto" (text in a terminal, json otherwise) | "json" | "text"


secrets = Secrets()
infra = Infra()
app_config = AppConfig()


def validate_required_config(settings: Secrets | None = None) -> None:
    """Fail fast on startup when a required secret is empty.

    Args:
        settings: The secrets to check; defaults to the module-level ``secrets``.

    Raises:
        RuntimeError: If one or more required settings are empty. The message names
            them, never their values.
    """
    missing = (settings or secrets).missing_required()
    if missing:
        raise RuntimeError("Required settings missing in .env: " + ", ".join(missing))
