from __future__ import annotations

import pytest
from pydantic import BaseModel

from agent_library.shared.container import ServiceContainer
from agent_library.shared.db.sql_client import InMemoryRepository
from agent_library.shared.llm.azure_openai import StubLLMClient
from agent_library.shared.retry import RetryPolicy, retry_async
from agent_library.shared.storage.azure_blob import InMemoryBlobStorage


async def test_stub_llm_keyed_response():
    llm = StubLLMClient(responses={"name": "Hi!"}, default="fallback")
    assert await llm.complete(system="s", prompt="your name") == "Hi!"
    assert await llm.complete(system="s", prompt="other") == "fallback"


async def test_stub_llm_structured():
    class Out(BaseModel):
        ok: bool

    llm = StubLLMClient(structured_defaults={"ok": True})
    res = await llm.structured(system="s", prompt="p", schema=Out)
    assert res.ok is True


async def test_in_memory_blob_roundtrip():
    store = InMemoryBlobStorage()
    await store.upload("a/b.txt", b"hello")
    assert await store.download("a/b.txt") == b"hello"
    assert await store.list("a/") == ["a/b.txt"]
    assert await store.delete("a/b.txt") is True
    assert await store.list("a/") == []


async def test_in_memory_repository():
    class Row(BaseModel):
        id: int
        name: str

    repo: InMemoryRepository[Row, int] = InMemoryRepository()
    await repo.add(Row(id=1, name="x"))
    assert (await repo.get(1)).name == "x"
    await repo.update(Row(id=1, name="y"))
    assert (await repo.get(1)).name == "y"
    assert len(await repo.list()) == 1
    assert await repo.delete(1) is True


async def test_retry_eventually_succeeds():
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("nope")
        return "ok"

    result = await retry_async(flaky, RetryPolicy(max_attempts=5, base_delay=0))
    assert result == "ok"
    assert calls["n"] == 3


def test_container_unconfigured_service_errors():
    c = ServiceContainer.from_settings()
    with pytest.raises(RuntimeError):
        _ = c.llm  # Azure not configured in default settings
