from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from app.tools.encoders import torch_utils
from app.tools.encoders.base import EncoderError
from app.tools.encoders.bge_m3 import BGEM3TextEncoder
from app.tools.encoders.siglip2 import SigLIP2ImageEncoder


class _Batch(dict):
    """What a Hugging Face processor returns: a dict with ``.to(device)``."""

    def to(self, device):
        return self


class _FakeProcessor:
    def __call__(self, images, return_tensors):
        return _Batch(pixel_values=torch.ones(len(images), 3))


class _FakeVisionModel:
    def __init__(self, dim: int, as_model_output: bool = True):
        self.dim, self.as_model_output, self.batches = dim, as_model_output, []

    def get_image_features(self, pixel_values):
        self.batches.append(pixel_values.shape[0])
        out = torch.arange(1, self.dim + 1, dtype=torch.float32).repeat(pixel_values.shape[0], 1)
        return SimpleNamespace(pooler_output=out) if self.as_model_output else out


def _siglip(model, batch_size=2, dim=4):
    return SigLIP2ImageEncoder(
        model, _FakeProcessor(), model_name="fake", device="cpu", dim=dim, batch_size=batch_size
    )


def _images(n):
    return [Image.new("RGB", (4, 4)) for _ in range(n)]


@pytest.mark.parametrize("as_model_output", [True, False])
def test_siglip_batches_normalises_and_keeps_order(as_model_output):
    model = _FakeVisionModel(dim=4, as_model_output=as_model_output)
    vectors = _siglip(model, batch_size=2).encode(_images(5))
    assert model.batches == [2, 2, 1]
    assert len(vectors) == 5
    for vector in vectors:
        assert len(vector) == 4
        assert sum(v * v for v in vector) == pytest.approx(1.0)


def test_siglip_rejects_a_wrong_dimension():
    with pytest.raises(EncoderError, match="5-dim"):
        _siglip(_FakeVisionModel(dim=5), dim=4).encode(_images(1))


def test_siglip_wraps_model_failures():
    model = _FakeVisionModel(dim=4)
    model.get_image_features = lambda **_: (_ for _ in ()).throw(RuntimeError("CUDA OOM"))
    with pytest.raises(EncoderError, match="CUDA OOM"):
        _siglip(model).encode(_images(1))


def test_siglip_empty_input_returns_empty_without_running_the_model():
    model = _FakeVisionModel(dim=4)
    assert _siglip(model).encode([]) == []
    assert model.batches == []


class _FakeTokenizer:
    def __call__(self, texts, **kwargs):
        self.kwargs = kwargs
        return {"input_ids": torch.ones(len(texts), 3, dtype=torch.long)}


class _FakeTextModel:
    def __init__(self, hidden):
        self.hidden = hidden

    def __call__(self, input_ids):
        return SimpleNamespace(last_hidden_state=self.hidden.repeat(input_ids.shape[0], 1, 1))


def test_bge_m3_uses_the_cls_token_then_normalises():
    # Token 0 ([CLS]) is [3, 4] → normalised [0.6, 0.8]; the other tokens are ignored.
    # (Mean pooling would give [2, 2] → [0.707, 0.707].)
    hidden = torch.tensor([[[3.0, 4.0], [1.0, 0.0]]])
    tokenizer = _FakeTokenizer()
    encoder = BGEM3TextEncoder(
        _FakeTextModel(hidden), tokenizer, model_name="fake", device="cpu", dim=2, max_tokens=16
    )
    vectors = encoder.encode(["black ribbed beanie", "hoodie"])
    assert vectors == [[pytest.approx(0.6), pytest.approx(0.8)]] * 2
    assert tokenizer.kwargs["max_length"] == 16
    assert tokenizer.kwargs["truncation"] is True


def test_bge_m3_vector_does_not_depend_on_padding():
    # Same [CLS] state, different padding positions after it → same vector.
    short = torch.tensor([[[0.0, 2.0], [0.0, 0.0]]])
    padded = torch.tensor([[[0.0, 2.0], [9.0, 9.0]]])
    make = lambda hidden: BGEM3TextEncoder(  # noqa: E731
        _FakeTextModel(hidden), _FakeTokenizer(), model_name="fake", device="cpu", dim=2, max_tokens=8
    )
    assert make(short).encode_one("beanie") == make(padded).encode_one("beanie")


def test_bge_m3_encode_one_returns_a_single_vector():
    hidden = torch.tensor([[[0.0, 2.0]]])
    encoder = BGEM3TextEncoder(
        _FakeTextModel(hidden), _FakeTokenizer(), model_name="fake", device="cpu", dim=2, max_tokens=8
    )
    assert encoder.encode_one("beanie") == [0.0, 1.0]


def test_l2_normalize_and_to_vectors():
    out = torch_utils.to_vectors(torch_utils.l2_normalize(torch.tensor([[3.0, 4.0]], dtype=torch.float16)))
    assert out == [[pytest.approx(0.6, abs=1e-3), pytest.approx(0.8, abs=1e-3)]]
    assert isinstance(out[0][0], float)


@pytest.mark.parametrize(
    ("preference", "cuda", "expected"),
    [("auto", True, "cuda"), ("auto", False, "cpu"), ("cuda", False, "cpu"), ("cpu", True, "cpu")],
)
def test_resolve_device(monkeypatch, preference, cuda, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert torch_utils.resolve_device(preference) == expected


def test_resolve_device_rejects_unknown_values():
    with pytest.raises(ValueError):
        torch_utils.resolve_device("tpu")


def test_siglip_text_tower_is_dropped_and_vision_kept():
    from app.tools.encoders.siglip2 import drop_text_tower

    model = torch.nn.Module()
    model.vision_model = torch.nn.Linear(2, 2)
    model.text_model = torch.nn.Linear(2, 2)
    out = drop_text_tower(model)
    assert out is model and model.text_model is None and model.vision_model is not None
    assert sum(p.numel() for p in model.parameters()) == 6  # vision weights only
    assert drop_text_tower(model) is model  # idempotent
