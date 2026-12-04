from dataclasses import replace

import pytest

from app.core.config import AppConfig, Secrets
from app.tools import factory
from app.tools.image_store.local import LocalImageStore
from tests.fakes import (
    FakeImageEncoder,
    FakeImageStore,
    FakeReranker,
    FakeTextEncoder,
    FakeVectorIndex,
)


@pytest.mark.parametrize(
    ("field", "build"),
    [
        ("IMAGE_ENCODER_PROVIDER", lambda c: factory.build_image_encoder(c, "cpu")),
        ("TEXT_ENCODER_PROVIDER", lambda c: factory.build_text_encoder(c, "cpu")),
        ("IMAGE_STORE_PROVIDER", lambda c: factory.build_image_store(c, None)),
    ],
)
def test_unknown_providers_are_rejected(field, build):
    with pytest.raises(ValueError, match="Unknown"):
        build(replace(AppConfig(), **{field: "nope"}))


def test_unknown_vector_index_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        factory.build_vector_indexes(AppConfig(), Secrets(_env_file=None), "nope")


def test_local_vector_indexes_are_built_in_the_local_dir(tmp_path):
    from app.tools.vector_index.local import LocalVectorIndex

    indexes = factory.build_vector_indexes(AppConfig(), Secrets(_env_file=None), "local", tmp_path)
    assert isinstance(indexes.image, LocalVectorIndex) and indexes.image.dimension == 768
    assert indexes.text.dimension == 1024


def test_unknown_reranker_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        factory.build_reranker(AppConfig(), Secrets(_env_file=None), "nope")


def test_local_image_store_is_built_from_the_image_dir(tmp_path):
    store = factory.build_image_store(AppConfig(), tmp_path)
    assert isinstance(store, LocalImageStore) and store.root == tmp_path.resolve()


def test_fakes_implement_the_full_contracts():
    # Instantiation fails if a contract gains an abstract method the fake lacks.
    for fake in (FakeImageEncoder(), FakeTextEncoder(), FakeVectorIndex(), FakeReranker(), FakeImageStore()):
        assert fake is not None
