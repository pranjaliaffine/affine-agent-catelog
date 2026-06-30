"""LLM client abstraction.

Agents depend on the ``LLMClient`` Protocol (DIP), never on a provider SDK. The
Azure implementation lazy-imports ``openai`` so the framework — and its tests —
import cleanly without the optional dependency installed.
"""

from __future__ import annotations

import json
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from agent_library.shared.config import AzureOpenAISettings
from agent_library.shared.retry import RetryPolicy, retry_async

TModel = TypeVar("TModel", bound=BaseModel)


@runtime_checkable
class LLMClient(Protocol):
    """Provider-agnostic chat interface."""

    async def complete(self, *, system: str, prompt: str, **kwargs: Any) -> str: ...

    async def json_complete(
        self, *, system: str, prompt: str, **kwargs: Any
    ) -> dict[str, Any]: ...

    async def structured(
        self, *, system: str, prompt: str, schema: type[TModel], **kwargs: Any
    ) -> TModel: ...


class AzureOpenAIClient:
    """Async Azure OpenAI chat client with retries and structured outputs."""

    def __init__(self, settings: AzureOpenAISettings) -> None:
        if not settings.configured:
            raise ValueError("Azure OpenAI is not configured (endpoint/api_key missing).")
        self._settings = settings
        self._client: Any | None = None
        self._policy = RetryPolicy(
            max_attempts=settings.max_retries,
            retry_on=(Exception,),
        )

    def _ensure_client(self) -> Any:
        if self._client is None:
            from openai import AsyncAzureOpenAI  # lazy, optional dependency

            self._client = AsyncAzureOpenAI(
                azure_endpoint=self._settings.endpoint,
                api_key=self._settings.api_key,
                api_version=self._settings.api_version,
                timeout=self._settings.timeout_seconds,
            )
        return self._client

    async def _chat(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        client = self._ensure_client()

        async def call() -> Any:
            return await client.chat.completions.create(
                model=self._settings.deployment,
                messages=messages,
                **kwargs,
            )

        return await retry_async(call, self._policy)

    async def complete(self, *, system: str, prompt: str, **kwargs: Any) -> str:
        resp = await self._chat(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            **kwargs,
        )
        return resp.choices[0].message.content or ""

    async def json_complete(
        self, *, system: str, prompt: str, **kwargs: Any
    ) -> dict[str, Any]:
        kwargs.setdefault("response_format", {"type": "json_object"})
        raw = await self.complete(system=system, prompt=prompt, **kwargs)
        return json.loads(raw)

    async def structured(
        self, *, system: str, prompt: str, schema: type[TModel], **kwargs: Any
    ) -> TModel:
        schema_json = json.dumps(schema.model_json_schema())
        sys_msg = (
            f"{system}\n\nRespond with ONLY a JSON object matching this schema:\n"
            f"{schema_json}"
        )
        data = await self.json_complete(system=sys_msg, prompt=prompt, **kwargs)
        return schema.model_validate(data)


class StubLLMClient:
    """Deterministic in-memory LLM for tests and offline development.

    Returns canned responses keyed by substring match against the prompt, with a
    default fallback. Structured calls construct the model from ``defaults``.
    """

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        default: str = "",
        structured_defaults: dict[str, Any] | None = None,
    ) -> None:
        self._responses = responses or {}
        self._default = default
        self._structured_defaults = structured_defaults or {}
        self.calls: list[dict[str, str]] = []

    async def complete(self, *, system: str, prompt: str, **kwargs: Any) -> str:
        self.calls.append({"system": system, "prompt": prompt})
        for needle, reply in self._responses.items():
            if needle in prompt:
                return reply
        return self._default

    async def json_complete(
        self, *, system: str, prompt: str, **kwargs: Any
    ) -> dict[str, Any]:
        text = await self.complete(system=system, prompt=prompt, **kwargs)
        try:
            return json.loads(text) if text else {}
        except json.JSONDecodeError:
            return {}

    async def structured(
        self, *, system: str, prompt: str, schema: type[TModel], **kwargs: Any
    ) -> TModel:
        self.calls.append({"system": system, "prompt": prompt})
        return schema.model_validate(self._structured_defaults)


__all__ = ["LLMClient", "AzureOpenAIClient", "StubLLMClient"]
