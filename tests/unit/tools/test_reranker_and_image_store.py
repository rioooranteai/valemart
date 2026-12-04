from types import SimpleNamespace

import pytest
from PIL import Image

from app.tools.image_store.base import ImageStoreError, is_valid_product_id
from app.tools.image_store.local import LocalImageStore
from app.tools.reranker.base import RerankError
from app.tools.reranker.pinecone_reranker import PineconeReranker


# ── reranker ────────────────────────────────────────────────────────────────────────
class _Inference:
    def __init__(self, fail=False):
        self.fail, self.kwargs = fail, None

    def rerank(self, **kwargs):
        self.kwargs = kwargs
        if self.fail:
            raise RuntimeError("429 Too Many Requests")
        return SimpleNamespace(data=[SimpleNamespace(index=1, score=0.92), SimpleNamespace(index=0, score=0.1)])


def test_pinecone_reranker_sends_texts_and_maps_hits():
    inference = _Inference()
    reranker = PineconeReranker(SimpleNamespace(inference=inference), model="pinecone-rerank-v0")
    hits = reranker.rerank("black beanie", ["white sneakers", "black ribbed beanie"], top_n=10)
    assert [(h.index, h.score) for h in hits] == [(1, 0.92), (0, 0.1)]
    assert inference.kwargs["model"] == "pinecone-rerank-v0"
    assert inference.kwargs["documents"] == [{"text": "white sneakers"}, {"text": "black ribbed beanie"}]
    assert inference.kwargs["top_n"] == 2  # capped at the number of documents
    assert inference.kwargs["rank_fields"] == ["text"]


def test_pinecone_reranker_wraps_failures_and_skips_empty_input():
    inference = _Inference(fail=True)
    reranker = PineconeReranker(SimpleNamespace(inference=inference), model="m")
    assert reranker.rerank("q", [], top_n=5) == []
    assert inference.kwargs is None
    with pytest.raises(RerankError, match="429"):
        reranker.rerank("q", ["doc"], top_n=5)


# ── image store ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("product_id", "valid"),
    [("0111586001", True), ("011158600", False), ("01115860011", False), ("..\\..\\.env", False), ("../0111586001", False), ("", False)],
)
def test_product_id_format(product_id, valid):
    assert is_valid_product_id(product_id) is valid


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    Image.new("RGB", (2, 3), "red").save(root / "0111586001.jpg")
    (root / "0222222001.jpg").write_bytes(b"not a jpeg")
    (tmp_path / "secret.jpg").write_bytes(b"outside the root")
    return LocalImageStore(root)


def test_find_returns_the_photo_with_its_media_type(store):
    found = store.find("0111586001")
    assert found is not None
    assert found.path.name == "0111586001.jpg" and found.media_type == "image/jpeg"
    assert store.find("0999999001") is None


@pytest.mark.parametrize("attack", ["../secret", "..\\secret", "/etc/passwd", "0111586001/../../secret"])
def test_find_never_leaves_the_root(store, attack):
    assert store.find(attack) is None


def test_load_returns_rgb_and_raises_on_a_corrupt_file(store):
    image = store.load("0111586001")
    assert image is not None and image.mode == "RGB" and image.size == (2, 3)
    assert store.load("0999999001") is None
    with pytest.raises(ImageStoreError):
        store.load("0222222001")


def test_count(store, tmp_path):
    assert store.count() == 2
    assert LocalImageStore(tmp_path / "missing").count() == 0


class _Tokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, queries, texts, **kwargs):
        import torch

        self.calls.append((list(queries), list(texts), kwargs))
        # The "logit" of each pair is the text length, so longer texts rank higher.
        return {"input_ids": torch.tensor([[float(len(t))] for t in texts])}


class _CrossEncoder:
    def __call__(self, input_ids):
        return SimpleNamespace(logits=input_ids)


def _local(batch_size=2):
    from app.tools.reranker.local_reranker import LocalReranker

    tokenizer = _Tokenizer()
    reranker = LocalReranker(
        _CrossEncoder(), tokenizer, model_name="m", device="cpu", max_tokens=8, batch_size=batch_size
    )
    return reranker, tokenizer


def test_local_reranker_scores_pairs_in_batches_and_sorts():
    reranker, tokenizer = _local(batch_size=2)
    hits = reranker.rerank("q", ["aa", "a", "aaaa", "aaa", "aaaaa"], top_n=3)
    assert [h.index for h in hits] == [4, 2, 3]
    assert all(0 < h.score < 1 for h in hits)  # sigmoid, as Pinecone reports
    assert len(tokenizer.calls) == 3  # 5 pairs in batches of 2
    queries, _, kwargs = tokenizer.calls[0]
    assert queries == ["q", "q"] and kwargs["truncation"] is True and kwargs["max_length"] == 8
    assert reranker.model == "m (local, cpu)"


def test_local_reranker_wraps_failures_and_skips_empty_input():
    from app.tools.reranker.local_reranker import LocalReranker

    reranker, _ = _local()
    assert reranker.rerank("q", [], top_n=5) == []
    broken = LocalReranker(
        lambda **_: 1 / 0, _Tokenizer(), model_name="m", device="cpu", max_tokens=8, batch_size=4
    )
    with pytest.raises(RerankError, match="Local rerank"):
        broken.rerank("q", ["a"], top_n=1)


def test_pinecone_reranker_needs_no_warm_up_call():
    client = SimpleNamespace(inference=None)  # any call would fail
    PineconeReranker(client, model="m").warm_up()
