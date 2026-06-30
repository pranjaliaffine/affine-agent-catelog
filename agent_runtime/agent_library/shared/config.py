"""Environment-driven configuration.

A single ``Settings`` object is loaded once and injected everywhere via the
service container. Nested settings use ``__`` as the env delimiter, e.g.
``AGENT_AZURE_OPENAI__API_KEY``.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AzureOpenAISettings(BaseModel):
    endpoint: str | None = None
    api_key: str | None = None
    api_version: str = "2024-10-21"
    deployment: str = "gpt-4o"
    timeout_seconds: float = 60.0
    max_retries: int = 3

    @property
    def configured(self) -> bool:
        return bool(self.endpoint and self.api_key)


class AzureBlobSettings(BaseModel):
    connection_string: str | None = None
    account_url: str | None = None
    default_container: str = "agent-artifacts"

    @property
    def configured(self) -> bool:
        return bool(self.connection_string or self.account_url)


class SQLSettings(BaseModel):
    # Async SQLAlchemy URL, e.g. postgresql+asyncpg://user:pass@host/db
    dsn: str | None = None
    pool_size: int = 5
    max_overflow: int = 10
    echo: bool = False

    @property
    def configured(self) -> bool:
        return bool(self.dsn)


class LoggingSettings(BaseModel):
    level: str = "INFO"
    # Aliased to "json" so AGENT_LOGGING__JSON and {"json": ...} still work,
    # while avoiding shadowing BaseModel.json on the attribute itself.
    json_logs: bool = Field(default=True, alias="json")

    model_config = ConfigDict(populate_by_name=True)


class Settings(BaseSettings):
    """Top-level application settings."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "agent-launchpad"
    environment: str = "development"

    azure_openai: AzureOpenAISettings = Field(default_factory=AzureOpenAISettings)
    azure_blob: AzureBlobSettings = Field(default_factory=AzureBlobSettings)
    sql: SQLSettings = Field(default_factory=SQLSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    #: Packages/paths the loader scans for agents on startup.
    agent_packages: list[str] = Field(default_factory=list)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor (one read per process)."""
    return Settings()


__all__ = [
    "AzureOpenAISettings",
    "AzureBlobSettings",
    "SQLSettings",
    "LoggingSettings",
    "Settings",
    "get_settings",
]
