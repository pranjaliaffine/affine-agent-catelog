"""The agent abstraction.

``BaseAgent`` is a *template method*: subclasses implement four async hooks
(``validate_input``, ``execute``, ``validate_output``, ``get_metadata``) and the
framework's ``run`` orchestrates them with timing and uniform error wrapping.
``LLMAgent`` and ``RuleBasedAgent`` are convenience bases — they share the
identical interface, so a planner never needs to special-case them.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, ClassVar, Generic, TypeVar

from agent_library.base.contracts import (
    AgentInput,
    AgentOutput,
    ExecutionContext,
    ExecutionStatus,
)
from agent_library.base.exceptions import (
    AgentException,
    RegistryException,
    ValidationException,
)
from agent_library.base.metadata import AgentKind, AgentMetadata

TIn = TypeVar("TIn")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class BaseAgent(ABC, Generic[TIn]):
    """Base class every agent must inherit from.

    Subclasses declare a class-level ``metadata`` attribute; the framework
    enforces its presence at class-creation time so misconfigured agents fail
    fast rather than at execution time.
    """

    metadata: ClassVar[AgentMetadata]
    #: Set True on intermediate, non-instantiable bases to skip metadata checks.
    __abstract_agent__: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("__abstract_agent__"):
            return
        if inspect.isabstract(cls):
            return
        md = getattr(cls, "metadata", None)
        if not isinstance(md, AgentMetadata):
            raise RegistryException(
                f"Agent class '{cls.__name__}' must define a class-level "
                f"'metadata: AgentMetadata' attribute."
            )

    # ----- hooks every concrete agent implements --------------------------- #

    @abstractmethod
    async def validate_input(self, agent_input: AgentInput) -> TIn:
        """Parse/validate the raw envelope into a typed, trusted payload."""

    @abstractmethod
    async def execute(self, payload: TIn, context: ExecutionContext) -> Any:
        """Run the agent's core logic. Returns a result for output validation."""

    @abstractmethod
    async def validate_output(self, result: Any) -> dict[str, Any]:
        """Validate ``execute``'s result and return a JSON-serialisable dict."""

    async def get_metadata(self) -> AgentMetadata:
        """Return this agent's metadata. Override only to compute it lazily."""
        return type(self).metadata

    # ----- template method ------------------------------------------------- #

    async def run(self, agent_input: AgentInput, context: ExecutionContext) -> AgentOutput:
        """Orchestrate the lifecycle, timing it and normalising all errors.

        Raises ``ValidationException``/``AgentException`` on failure; retry and
        failure-to-output conversion are owned by the executor, keeping this
        method a clean, single-attempt pipeline.
        """
        name = type(self).metadata.agent_name
        started = _utcnow()
        t0 = perf_counter()

        try:
            validated = await self.validate_input(agent_input)
        except ValidationException:
            raise
        except Exception as exc:  # noqa: BLE001 - normalise to framework error
            raise ValidationException(
                f"Input validation failed for '{name}': {exc}",
                phase="input",
                agent=name,
            ) from exc

        try:
            result = await self.execute(validated, context)
        except AgentException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AgentException(
                f"Execution failed for '{name}': {exc}", agent=name
            ) from exc

        try:
            data = await self.validate_output(result)
        except ValidationException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ValidationException(
                f"Output validation failed for '{name}': {exc}",
                phase="output",
                agent=name,
            ) from exc

        finished = _utcnow()
        return AgentOutput(
            agent=name,
            status=ExecutionStatus.SUCCESS,
            data=data,
            attempts=context.attempt,
            started_at=started,
            finished_at=finished,
            duration_ms=(perf_counter() - t0) * 1000.0,
            metadata={"kind": type(self).metadata.kind.value},
        )


class RuleBasedAgent(BaseAgent[TIn], ABC):
    """Deterministic agent with no LLM dependency."""

    __abstract_agent__ = True


class LLMAgent(BaseAgent[TIn], ABC):
    """Agent backed by an LLM client resolved from the execution context.

    Subclasses call ``self.complete(...)`` / ``self.structured(...)`` instead of
    touching a provider SDK directly, which keeps them testable against a stub
    client and free of provider-specific code.
    """

    __abstract_agent__ = True

    async def complete(
        self,
        context: ExecutionContext,
        *,
        system: str,
        prompt: str,
        **kwargs: Any,
    ) -> str:
        client = context.services.llm
        return await client.complete(system=system, prompt=prompt, **kwargs)

    async def structured(
        self,
        context: ExecutionContext,
        *,
        system: str,
        prompt: str,
        schema: type[Any],
        **kwargs: Any,
    ) -> Any:
        client = context.services.llm
        return await client.structured(
            system=system, prompt=prompt, schema=schema, **kwargs
        )


__all__ = ["BaseAgent", "RuleBasedAgent", "LLMAgent", "AgentKind", "TIn"]
