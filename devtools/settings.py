"""Credentials used only by devtools (read from ``.env`` or the environment)."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.config import PROJECT_ROOT


class DevtoolsSecrets(BaseSettings):
    """Kaggle credentials.

    Either ``KAGGLE_API_TOKEN`` (new-style token, sent as a Bearer token) or the legacy
    ``KAGGLE_USERNAME`` + ``KAGGLE_KEY`` pair. The H&M competition rules must have been
    accepted once on kaggle.com with the same account.

    Attributes:
        KAGGLE_API_TOKEN: New-style API token.
        KAGGLE_USERNAME: Legacy user name.
        KAGGLE_KEY: Legacy API key.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    KAGGLE_API_TOKEN: str = ""
    KAGGLE_USERNAME: str = ""
    KAGGLE_KEY: str = ""
