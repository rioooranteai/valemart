"""Index administration for ``build_index --recreate``: destructive, devtools only.

Not part of the ``BaseVectorIndex`` contract on purpose: the API must never be able to
create or empty an index.
"""

from __future__ import annotations

import logging

from app.core.config import AppConfig, Secrets

logger = logging.getLogger(__name__)


def ensure_index(config: AppConfig, secrets: Secrets, name: str, dimension: int, cloud: str, region: str) -> bool:
    """Create a serverless cosine index if it does not exist.

    Returns:
        True when the index was created, False when it already existed.

    Raises:
        RuntimeError: When an existing index has a different dimension.
    """
    from pinecone import Pinecone, ServerlessSpec

    client = Pinecone(api_key=secrets.PINECONE_API_KEY)
    if client.has_index(name):
        existing = client.describe_index(name).dimension
        if existing != dimension:
            raise RuntimeError(f"Index '{name}' has dimension {existing}, expected {dimension}.")
        return False
    client.create_index(
        name=name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud=cloud, region=region),
    )
    logger.info("Created index '%s' (%d dims, cosine, %s/%s).", name, dimension, cloud, region)
    return True


def clear_namespace(config: AppConfig, secrets: Secrets, name: str) -> None:
    """Delete every vector in the configured namespace of one index."""
    from pinecone import Pinecone

    index = Pinecone(api_key=secrets.PINECONE_API_KEY).Index(name)
    index.delete(delete_all=True, namespace=config.PINECONE_NAMESPACE)
    logger.warning("Deleted every vector in '%s' / '%s'.", name, config.PINECONE_NAMESPACE)
