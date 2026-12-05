from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from app.core.config import AppConfig, Infra, Secrets, validate_required_config


def _secrets(**values) -> Secrets:
    # _env_file=None: never read the developer's real .env in tests.
    return Secrets(_env_file=None, **values)


def test_missing_required_lists_empty_pinecone_key():
    assert _secrets(PINECONE_API_KEY="").missing_required() == ["PINECONE_API_KEY"]
    assert _secrets(PINECONE_API_KEY="   ").missing_required() == ["PINECONE_API_KEY"]
    assert _secrets(PINECONE_API_KEY="pc-key").missing_required() == []


def test_validate_required_config_names_the_setting_but_not_its_value():
    with pytest.raises(RuntimeError, match="PINECONE_API_KEY"):
        validate_required_config(_secrets(PINECONE_API_KEY=""))
    validate_required_config(_secrets(PINECONE_API_KEY="pc-key"))  # does not raise


def test_cors_origins_are_split_and_trimmed():
    secrets = _secrets(ALLOWED_ORIGINS=" http://a.test , ,http://b.test ")
    assert secrets.cors_origins == ["http://a.test", "http://b.test"]


def test_image_dir_defaults_under_data_dir(tmp_path: Path):
    assert Infra(DATA_DIR=tmp_path).image_dir == tmp_path / "hm" / "images"
    assert Infra(DATA_DIR=tmp_path, IMAGE_DIR=tmp_path / "x").image_dir == tmp_path / "x"


def test_app_config_is_immutable():
    with pytest.raises(FrozenInstanceError):
        AppConfig().RRF_K = 1  # type: ignore[misc]


def test_app_config_search_limits_are_consistent():
    cfg = AppConfig()
    assert 1 <= cfg.DEFAULT_TOP_K <= cfg.MAX_TOP_K
    assert 0.0 <= cfg.DEFAULT_IMAGE_WEIGHT <= 1.0
    assert cfg.MAX_TOP_K <= cfg.IMAGE_CANDIDATES


def test_provider_settings_are_case_insensitive_and_checked(monkeypatch):
    import pydantic

    monkeypatch.setenv("RERANKER_PROVIDER", "LOCAL")
    monkeypatch.setenv("VECTOR_INDEX_PROVIDER", " Pinecone ")
    infra = Infra()
    assert (infra.RERANKER_PROVIDER, infra.VECTOR_INDEX_PROVIDER) == ("local", "pinecone")

    monkeypatch.setenv("VECTOR_INDEX_PROVIDER", "faiss")
    with pytest.raises(pydantic.ValidationError):
        Infra()
