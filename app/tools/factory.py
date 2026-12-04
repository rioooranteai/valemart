"""The only module that picks concrete tool implementations.

Called by the composition root (``app/bootstrap``) at startup and by devtools scripts.
Services and routers depend on the ``Base…`` contracts in ``app/tools/<tool>/base.py`` and
receive their tools through constructors; they never import this module.

To switch a tool: add an implementation next to its ``base.py``, add a branch here, and
change the provider constant in ``app/core/config.py``.

Vendor SDKs are imported inside the builder that needs them, so importing this module
(e.g. in a unit test) does not load PyTorch or open network connections.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import AppConfig, Secrets
from app.tools.encoders.base import BaseImageEncoder, BaseTextEncoder
from app.tools.image_store.base import BaseImageStore
from app.tools.reranker.base import BaseReranker
from app.tools.vector_index.base import BaseVectorIndex


def _unknown(tool: str, provider: str) -> ValueError:
    return ValueError(f"Unknown {tool} provider: '{provider}'")


def build_image_encoder(config: AppConfig, device: str) -> BaseImageEncoder:
    """Load the image encoder named by ``IMAGE_ENCODER_PROVIDER``.

    Args:
        config: Application constants.
        device: ``cuda`` or ``cpu`` (already resolved).

    Returns:
        A loaded image encoder.

    Raises:
        ValueError: For an unknown provider.
        EncoderError: If the model cannot be loaded.
    """
    provider = config.IMAGE_ENCODER_PROVIDER.lower()
    if provider == "siglip2":
        from app.tools.encoders.siglip2 import SigLIP2ImageEncoder

        return SigLIP2ImageEncoder.load(
            model_name=config.SIGLIP_MODEL_NAME,
            device=device,
            dim=config.IMAGE_EMBEDDING_DIM,
            batch_size=config.IMAGE_BATCH_SIZE,
        )
    raise _unknown("image encoder", provider)


def build_text_encoder(config: AppConfig, device: str) -> BaseTextEncoder:
    """Load the text encoder named by ``TEXT_ENCODER_PROVIDER``.

    Args:
        config: Application constants.
        device: ``cuda`` or ``cpu`` (already resolved).

    Returns:
        A loaded text encoder.

    Raises:
        ValueError: For an unknown provider.
        EncoderError: If the model cannot be loaded.
    """
    provider = config.TEXT_ENCODER_PROVIDER.lower()
    if provider == "bge_m3":
        from app.tools.encoders.bge_m3 import BGEM3TextEncoder

        return BGEM3TextEncoder.load(
            model_name=config.BGE_M3_MODEL_NAME,
            device=device,
            dim=config.TEXT_EMBEDDING_DIM,
            max_tokens=config.TEXT_MAX_TOKENS,
            fp16=config.TEXT_ENCODER_FP16,
        )
    raise _unknown("text encoder", provider)


@dataclass(frozen=True)
class VectorIndexes:
    """The two indexes Vale Mart searches.

    Attributes:
        image: Photo vectors (SigLIP 2).
        text: Text vectors (BGE-M3).
    """

    image: BaseVectorIndex
    text: BaseVectorIndex


def build_vector_indexes(
    config: AppConfig, secrets: Secrets, provider: str = "pinecone", local_dir: Path | None = None
) -> VectorIndexes:
    """Connect to the image and text indexes of a provider.

    Args:
        config: Application constants (index names, namespace, dimensions).
        secrets: Credentials.
        provider: ``pinecone`` or ``local`` (``Infra.VECTOR_INDEX_PROVIDER``).
        local_dir: Folder of the local indexes (``Infra.local_index_dir``); for ``local``.

    Returns:
        Both index handles. No request is sent yet; the readiness check does that.

    Raises:
        ValueError: For an unknown provider.
    """
    provider = provider.lower()
    if provider == "local":
        from app.tools.vector_index.local import LocalVectorIndex

        if local_dir is None:
            raise ValueError("The local vector index needs local_dir.")
        return VectorIndexes(
            image=LocalVectorIndex(local_dir / config.PINECONE_IMAGE_INDEX, name=config.PINECONE_IMAGE_INDEX,
                                   dimension=config.IMAGE_EMBEDDING_DIM),
            text=LocalVectorIndex(local_dir / config.PINECONE_TEXT_INDEX, name=config.PINECONE_TEXT_INDEX,
                                  dimension=config.TEXT_EMBEDDING_DIM),
        )
    if provider == "pinecone":
        from pinecone.grpc import PineconeGRPC

        from app.tools.vector_index.pinecone.index import PineconeVectorIndex

        client = PineconeGRPC(api_key=secrets.PINECONE_API_KEY)
        return VectorIndexes(
            image=PineconeVectorIndex(
                client.Index(config.PINECONE_IMAGE_INDEX),
                name=config.PINECONE_IMAGE_INDEX,
                namespace=config.PINECONE_NAMESPACE,
                dimension=config.IMAGE_EMBEDDING_DIM,
            ),
            text=PineconeVectorIndex(
                client.Index(config.PINECONE_TEXT_INDEX),
                name=config.PINECONE_TEXT_INDEX,
                namespace=config.PINECONE_NAMESPACE,
                dimension=config.TEXT_EMBEDDING_DIM,
            ),
        )
    raise _unknown("vector index", provider)


def build_reranker(
    config: AppConfig, secrets: Secrets, provider: str, device: str = "cpu"
) -> BaseReranker:
    """Create the reranker named by ``provider`` (``Infra.RERANKER_PROVIDER``).

    Args:
        config: Application constants (rerank models, local batch size).
        secrets: Credentials (Pinecone).
        provider: ``pinecone`` or ``local``.
        device: ``cuda`` or ``cpu`` for the local model (already resolved).

    Returns:
        A reranker; a local one is loaded and ready.

    Raises:
        ValueError: For an unknown provider.
        RerankError: If the local model cannot be loaded.
    """
    provider = provider.lower()
    if provider == "local":
        from app.tools.reranker.local_reranker import LocalReranker

        return LocalReranker.load(
            model_name=config.LOCAL_RERANK_MODEL_NAME,
            device=device,
            max_tokens=config.LOCAL_RERANK_MAX_TOKENS,
            batch_size=config.LOCAL_RERANK_BATCH_SIZE,
            fp16=config.LOCAL_RERANK_FP16,
        )
    if provider == "pinecone":
        from pinecone import Pinecone

        from app.tools.reranker.pinecone_reranker import PineconeReranker

        client: Any = Pinecone(api_key=secrets.PINECONE_API_KEY)
        return PineconeReranker(client, model=config.RERANK_MODEL)
    raise _unknown("reranker", provider)


def build_image_store(config: AppConfig, image_dir: Path) -> BaseImageStore:
    """Create the image store named by ``IMAGE_STORE_PROVIDER``.

    Args:
        config: Application constants.
        image_dir: Folder with the product photos (``Infra.image_dir``).

    Returns:
        An image store.

    Raises:
        ValueError: For an unknown provider.
    """
    provider = config.IMAGE_STORE_PROVIDER.lower()
    if provider == "local":
        from app.tools.image_store.local import LocalImageStore

        return LocalImageStore(image_dir)
    raise _unknown("image store", provider)
