"""A small in-memory catalogue wired to the real services through the fake tools."""

import pytest
from PIL import Image

from app.core.concurrency import ModelExecutor
from tests.fakes import (
    FakeImageEncoder,
    FakeImageStore,
    FakeReranker,
    FakeTextEncoder,
    FakeVectorIndex,
    image_vector,
    text_vector,
)

# product_id, name, category, colour, index_group, rerank text
CATALOGUE = [
    ("0111586001", "Tights", "Leggings/Tights", "Black", "Ladieswear", "black tights leggings"),
    ("0222222001", "Ribbed beanie", "Hat/beanie", "Black", "Menswear", "black ribbed beanie hat"),
    ("0222222002", "Ribbed beanie", "Hat/beanie", "Grey", "Menswear", "grey ribbed beanie hat"),
    ("0333333001", "Hoodie", "Hoodie", "White", "Divided", "white hoodie sweatshirt"),
    ("0444444001", "Sports bra", "Bra", "Black", "Sport", "black sports bra"),
]


def photo(product_id: str) -> Image.Image:
    """A distinct 4x4 photo per product (its first pixel encodes the ID)."""
    n = int(product_id)
    return Image.new("RGB", (4, 4), (n % 251, n % 241, n % 239))


@pytest.fixture
def tools():
    image_index, text_index = FakeVectorIndex("fashion-image"), FakeVectorIndex("fashion-text")
    for pid, name, category, colour, group, text in CATALOGUE:
        meta = dict(name=name, category=category, colour=colour, index_group=group,
                    product_code=pid[:7], text=text, description=f"{name} in {colour}")
        image_index.add(f"{pid}#img", image_vector(photo(pid)), kind="img", **meta)
        text_index.add(f"{pid}#txt", text_vector(text), kind="txt", **meta)
    return {
        "image_encoder": FakeImageEncoder(),
        "text_encoder": FakeTextEncoder(),
        "image_index": image_index,
        "text_index": text_index,
        "reranker": FakeReranker(),
        "image_store": FakeImageStore({pid: photo(pid) for pid, *_ in CATALOGUE[:3]}),
    }


@pytest.fixture
def executor():
    pool = ModelExecutor(max_workers=2)
    yield pool
    pool.shutdown()
