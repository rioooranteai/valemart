"""The encoders reproduce the vectors stored in Pinecone, on real models and indexes.

Run with:  uv run pytest -m integration tests/integration/test_parity.py -s

Needs the GPU (or patience on CPU), PINECONE_API_KEY in .env and the photos in
data/hm/images. Reads the indexes only; never writes to them.

The stored vectors are the reference: a query is only meaningful if it is encoded exactly
as the catalogue was. For ten indexed products, the photo and the stored ``metadata.text``
are re-encoded and compared with the stored ``#img`` and ``#txt`` vectors, and each must
find its own product first.

History: on 2026-12-04 the photo encoder was also checked against the March 2026 code
(vectors and top-10 identical), and the text check found that the old code used mean
pooling while the index was built with [CLS] (cosine 0.75 vs 1.0000); see commit 61481ff.
"""

from __future__ import annotations

import math

import pytest

pytestmark = pytest.mark.integration

SAMPLE = 10
TOP_K = 10


@pytest.fixture(scope="module")
def tools():
    from app.bootstrap.tools import build_tools
    from app.core.config import app_config, infra, secrets

    return build_tools(app_config, secrets, infra)


@pytest.fixture(scope="module")
def sample(tools):
    """Ten indexed products that have a photo: (product_id, stored image, stored text)."""
    ids = []
    for vector_id in tools.image_index.list_ids():
        product_id = vector_id.split("#", 1)[0]
        if tools.image_store.find(product_id) is not None:
            ids.append(product_id)
        if len(ids) == SAMPLE:
            break
    if len(ids) < SAMPLE:
        pytest.skip("Not enough photos in the image store.")
    images = _stored(tools.image_index, [f"{p}#img" for p in ids])
    texts = _stored(tools.text_index, [f"{p}#txt" for p in ids])
    return [(p, images[f"{p}#img"], texts[f"{p}#txt"]) for p in ids]


def _stored(index, ids):
    """Raw stored vectors (values + metadata), through the Pinecone handle."""
    response = index._index.fetch(ids=ids, namespace=index._namespace)  # noqa: SLF001
    return {vid: (list(v.values), dict(v.metadata or {})) for vid, v in response.vectors.items()}


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_photos_reproduce_the_stored_image_vectors(tools, sample):
    for product_id, (stored, _), _ in sample:
        vector = tools.image_encoder.encode_one(tools.image_store.load(product_id))
        assert _cosine(vector, stored) > 0.999, product_id


def test_texts_reproduce_the_stored_text_vectors(tools, sample):
    for product_id, _, (stored, metadata) in sample:
        vector = tools.text_encoder.encode_one(metadata["text"])
        assert _cosine(vector, stored) > 0.999, product_id


def test_a_catalogue_photo_finds_its_product_first(tools, sample):
    for product_id, _, _ in sample:
        vector = tools.image_encoder.encode_one(tools.image_store.load(product_id))
        assert tools.image_index.query(vector, top_k=TOP_K)[0].product_id == product_id


def test_a_catalogue_text_finds_its_product_first(tools, sample):
    for product_id, _, (_, metadata) in sample:
        vector = tools.text_encoder.encode_one(metadata["text"])
        assert tools.text_index.query(vector, top_k=TOP_K)[0].product_id == product_id
