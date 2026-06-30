"""SQL access with a generic async repository pattern.

``Database`` owns the engine/session lifecycle (connection management).
``Repository`` is the persistence-agnostic Protocol agents/services depend on;
``SqlAlchemyRepository`` is the production implementation (SQLAlchemy async,
lazy-imported) and ``InMemoryRepository`` backs tests.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Generic, Protocol, TypeVar, runtime_checkable

from agent_library.shared.config import SQLSettings

T = TypeVar("T")
ID = TypeVar("ID")


@runtime_checkable
class Repository(Protocol[T, ID]):
    async def get(self, entity_id: ID) -> T | None: ...
    async def list(self, limit: int = 100, offset: int = 0) -> list[T]: ...
    async def add(self, entity: T) -> T: ...
    async def update(self, entity: T) -> T: ...
    async def delete(self, entity_id: ID) -> bool: ...


class Database:
    """Async engine + session factory with pooled connection management."""

    def __init__(self, settings: SQLSettings) -> None:
        if not settings.configured:
            raise ValueError("SQL is not configured (dsn missing).")
        self._settings = settings
        self._engine: Any | None = None
        self._sessionmaker: Any | None = None

    def _ensure_engine(self) -> None:
        if self._engine is not None:
            return
        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # lazy

        self._engine = create_async_engine(
            self._settings.dsn,
            pool_size=self._settings.pool_size,
            max_overflow=self._settings.max_overflow,
            echo=self._settings.echo,
            pool_pre_ping=True,
        )
        self._sessionmaker = async_sessionmaker(self._engine, expire_on_commit=False)

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        """Yield a session, committing on success and rolling back on error."""
        self._ensure_engine()
        assert self._sessionmaker is not None
        session = self._sessionmaker()
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    async def dispose(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()


class SqlAlchemyRepository(Generic[T, ID]):
    """Generic repository over a SQLAlchemy declarative model."""

    def __init__(self, session: Any, model: type[T], *, pk: str = "id") -> None:
        self._session = session
        self._model = model
        self._pk = pk

    async def get(self, entity_id: ID) -> T | None:
        return await self._session.get(self._model, entity_id)

    async def list(self, limit: int = 100, offset: int = 0) -> list[T]:
        from sqlalchemy import select  # lazy

        result = await self._session.execute(
            select(self._model).limit(limit).offset(offset)
        )
        return list(result.scalars().all())

    async def add(self, entity: T) -> T:
        self._session.add(entity)
        await self._session.flush()
        return entity

    async def update(self, entity: T) -> T:
        merged = await self._session.merge(entity)
        await self._session.flush()
        return merged

    async def delete(self, entity_id: ID) -> bool:
        entity = await self.get(entity_id)
        if entity is None:
            return False
        await self._session.delete(entity)
        await self._session.flush()
        return True


class InMemoryRepository(Generic[T, ID]):
    """Dict-backed repository for tests. Reads ``pk`` attribute off entities."""

    def __init__(self, pk: str = "id") -> None:
        self._pk = pk
        self._store: dict[Any, T] = {}

    def _key(self, entity: T) -> Any:
        return getattr(entity, self._pk)

    async def get(self, entity_id: ID) -> T | None:
        return self._store.get(entity_id)

    async def list(self, limit: int = 100, offset: int = 0) -> list[T]:
        return list(self._store.values())[offset : offset + limit]

    async def add(self, entity: T) -> T:
        self._store[self._key(entity)] = entity
        return entity

    async def update(self, entity: T) -> T:
        self._store[self._key(entity)] = entity
        return entity

    async def delete(self, entity_id: ID) -> bool:
        return self._store.pop(entity_id, None) is not None


__all__ = [
    "Repository",
    "Database",
    "SqlAlchemyRepository",
    "InMemoryRepository",
]
