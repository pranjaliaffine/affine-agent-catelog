"""Dependency-injection container for shared services.

A single ``ServiceContainer`` is constructed per process from ``Settings`` and
injected into every ``ExecutionContext``. Clients are built lazily on first
access so that unconfigured/optional services never block startup. Fakes can be
injected directly (constructor overrides) for tests.
"""

from __future__ import annotations

from typing import Optional

from agent_library.shared.config import Settings, get_settings
from agent_library.shared.db.sql_client import Database
from agent_library.shared.llm.azure_openai import (
    AzureOpenAIClient,
    LLMClient,
    StubLLMClient,
)
from agent_library.shared.storage.azure_blob import (
    AzureBlobStorage,
    BlobStorage,
    InMemoryBlobStorage,
)


class ServiceContainer:
    """Lazily-resolved holder of LLM, storage, and database services."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm: Optional[LLMClient] = None,
        storage: Optional[BlobStorage] = None,
        database: Optional[Database] = None,
    ) -> None:
        self.settings = settings
        self._llm = llm
        self._storage = storage
        self._database = database

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:
            if not self.settings.azure_openai.configured:
                raise RuntimeError(
                    "LLM client requested but Azure OpenAI is not configured."
                )
            self._llm = AzureOpenAIClient(self.settings.azure_openai)
        return self._llm

    @property
    def storage(self) -> BlobStorage:
        if self._storage is None:
            cfg = self.settings.azure_blob
            if not cfg.configured:
                raise RuntimeError("Storage requested but Azure Blob is not configured.")
            self._storage = AzureBlobStorage(
                connection_string=cfg.connection_string,
                account_url=cfg.account_url,
                default_container=cfg.default_container,
            )
        return self._storage

    @property
    def database(self) -> Database:
        if self._database is None:
            if not self.settings.sql.configured:
                raise RuntimeError("Database requested but SQL is not configured.")
            self._database = Database(self.settings.sql)
        return self._database

    async def aclose(self) -> None:
        if isinstance(self._storage, AzureBlobStorage):
            await self._storage.aclose()
        if isinstance(self._database, Database):
            await self._database.dispose()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "ServiceContainer":
        return cls(settings or get_settings())

    @classmethod
    def for_testing(
        cls,
        *,
        llm: Optional[LLMClient] = None,
        storage: Optional[BlobStorage] = None,
        settings: Settings | None = None,
    ) -> "ServiceContainer":
        """Container pre-wired with in-memory/stub services."""
        return cls(
            settings or Settings(),
            llm=llm or StubLLMClient(),
            storage=storage or InMemoryBlobStorage(),
        )


__all__ = ["ServiceContainer"]
