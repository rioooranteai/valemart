"""Parity of the refactored tools with the March 2026 code and with the stored vectors.

- Photos: the new SigLIP 2 encoder must match the old code exactly (vectors and top-10).
- Text: the new BGE-M3 encoder uses [CLS] pooling, as the stored index does; the old code
  used mean pooling, so text is compared with the vectors stored in Pinecone instead.

Run with:  uv run pytest -m integration tests/integration/test_parity.py -s

Needs the GPU (or a lot of patience on CPU), PINECONE_API_KEY in .env, and photos in
data/hm/images. Reads the indexes only; never writes to them.

The models are loaded once, through the old ``EmbeddingService``; the new encoders wrap
those same model objects. A 4 GB GPU cannot hold two copies, and loading is the same
``from_pretrained`` call in both versions, so what is compared is exactly what changed:
how the models are called, pooled, normalised and converted to floats.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

PHOTO_COUNT = 5
TOP_K = 10


@pytest.fixture(scope="module")
def old():
    from services.embedding_service import EmbeddingService
    from services.pinecone_service import PineconeService

    return EmbeddingService(), PineconeService()


@pytest.fixture(scope="module")
def new(old):
    from app.core.config import app_config, secrets
    from app.tools.encoders.bge_m3 import BGEM3TextEncoder
    from app.tools.encoders.siglip2 import SigLIP2ImageEncoder
    from app.tools.factory import build_vector_indexes

    embedding, _ = old
    image_model, text_model = embedding._image_model, embedding._text_model
    image = SigLIP2ImageEncoder(
        image_model.model,
        image_model.processor,
        model_name=app_config.SIGLIP_MODEL_NAME,
        device=image_model.device,
        dim=app_config.IMAGE_EMBEDDING_DIM,
        batch_size=app_config.IMAGE_BATCH_SIZE,
    )
    text = BGEM3TextEncoder(
        text_model.model,
        text_model.tokenizer,
        model_name=app_config.BGE_M3_MODEL_NAME,
        device=text_model.device,
        dim=app_config.TEXT_EMBEDDING_DIM,
        max_tokens=app_config.TEXT_MAX_TOKENS,
    )
    return image, text, build_vector_indexes(app_config, secrets)


@pytest.fixture(scope="module")
def photos():
    from app.core.config import infra
    from app.tools.image_store.local import LocalImageStore

    store = LocalImageStore(infra.image_dir)
    ids = sorted(p.stem for p in Path(store.root).glob("*.jpg"))[:PHOTO_COUNT]
    if len(ids) < PHOTO_COUNT:
        pytest.skip(f"Need {PHOTO_COUNT} photos in {store.root}")
    return [(pid, store.load(pid)) for pid in ids]


def _flat(arr) -> list[float]:
    """The old code's ``to_1d_list``: what it actually sent to Pinecone."""
    if hasattr(arr, "ndim") and arr.ndim == 2:
        arr = arr.flatten()
    return [float(x) for x in arr.tolist()]


def _max_diff(a, b) -> float:
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_image_vectors_are_identical(old, new, photos):
    embedding, _ = old
    image, _, _ = new
    for product_id, photo in photos:
        assert _max_diff(_flat(embedding.encode_images(photo)), image.encode_one(photo)) == 0.0, product_id


def test_image_index_returns_the_same_top_10(old, new, photos):
    _, pinecone = old
    image, _, indexes = new
    for product_id, photo in photos:
        vector = image.encode_one(photo)
        old_ids = [m.id for m in pinecone.query_images(vector=vector, top_k=TOP_K).matches]
        new_ids = [m.id for m in indexes.image.query(vector, top_k=TOP_K)]
        assert new_ids == old_ids, product_id
        # Sanity: a catalogue photo finds itself first.
        assert new_ids[0] == f"{product_id}#img"


@pytest.fixture(scope="module")
def stored_texts(old, new):
    """Ten indexed products: their stored text vector and the text it was built from."""
    _, pinecone = old
    _, _, indexes = new
    ids = [m.id for m in indexes.text.query([1.0 / 32] * 1024, top_k=10)]
    raw = pinecone.text_index.fetch(ids=ids, namespace="Fashion Product").vectors
    return [(vid, raw[vid].metadata["text"], list(raw[vid].values)) for vid in ids]


def test_text_encoder_reproduces_the_stored_vectors(new, stored_texts):
    """Re-encoding metadata.text gives the stored vector: same model, same [CLS] pooling."""
    _, text, _ = new
    for vector_id, source, stored in stored_texts:
        assert _cosine(text.encode_one(source), stored) > 0.999, vector_id


def test_text_query_with_a_product_text_finds_that_product_first(new, stored_texts):
    _, text, indexes = new
    for vector_id, source, _ in stored_texts:
        assert indexes.text.query(text.encode_one(source), top_k=TOP_K)[0].id == vector_id
