"""Reusable, agent-independent input/output contracts.

``AgentInput``/``AgentOutput``/``WorkflowContext`` are JSON-serialisable Pydantic
models that cross process and API boundaries. ``ExecutionContext`` is a
runtime-only carrier for live services (LLM client, storage, db, logger) and is
deliberately *not* a Pydantic model, since it holds non-serialisable objects.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Self

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:  # avoid importing heavy/optional deps at runtime
    from agent_library.shared.config import Settings
    from agent_library.shared.container import ServiceContainer


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class ExecutionStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class AgentInput(BaseModel):
    """Untyped envelope handed to an agent.

    Agents convert ``data`` into their own validated model inside
    ``validate_input``; keeping the envelope generic is what makes the framework
    domain-agnostic.
    """

    model_config = ConfigDict(extra="forbid")

    data: dict[str, Any] = Field(default_factory=dict)
    source_agent: str | None = None

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    @classmethod
    def of(cls, **data: Any) -> Self:
        return cls(data=data)


class AgentOutput(BaseModel):
    """Serialisable result of a single agent run."""

    model_config = ConfigDict(extra="forbid")

    agent: str
    status: ExecutionStatus = ExecutionStatus.SUCCESS
    data: dict[str, Any] = Field(default_factory=dict)
    error: dict[str, Any] | None = None
    attempts: int = 1
    started_at: datetime = Field(default_factory=_utcnow)
    finished_at: datetime = Field(default_factory=_utcnow)
    duration_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status is ExecutionStatus.SUCCESS


class WorkflowContext(BaseModel):
    """Shared, serialisable state accumulated across a workflow run.

    ``state`` is the running payload merged forward between steps; ``outputs``
    is the audit trail keyed by agent name; ``history`` preserves ordering for
    agents that appear more than once.
    """

    model_config = ConfigDict(extra="forbid")

    workflow_id: str = Field(default_factory=lambda: _new_id("wf"))
    correlation_id: str = Field(default_factory=lambda: _new_id("corr"))
    state: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, AgentOutput] = Field(default_factory=dict)
    history: list[AgentOutput] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=_utcnow)

    def record(self, output: AgentOutput) -> None:
        self.outputs[output.agent] = output
        self.history.append(output)
        if output.ok:
            # Last-write-wins merge of produced data into the running state.
            self.state.update(output.data)

    def latest(self, agent: str) -> AgentOutput | None:
        return self.outputs.get(agent)


@dataclass(slots=True)
class ExecutionContext:
    """Runtime context injected into every agent run.

    Created once per workflow (or per ad-hoc agent invocation) and carries the
    dependency-injected service container plus correlation identifiers used for
    tracing and structured logging.
    """

    services: "ServiceContainer"
    settings: "Settings"
    logger: logging.Logger
    correlation_id: str = field(default_factory=lambda: _new_id("corr"))
    workflow_id: str | None = None
    workflow: WorkflowContext | None = None
    attempt: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    def child(self, **overrides: Any) -> "ExecutionContext":
        """Derive a context for a single step, overriding selected fields."""
        base = {
            "services": self.services,
            "settings": self.settings,
            "logger": self.logger,
            "correlation_id": self.correlation_id,
            "workflow_id": self.workflow_id,
            "workflow": self.workflow,
            "attempt": self.attempt,
            "extra": dict(self.extra),
        }
        base.update(overrides)
        return ExecutionContext(**base)


__all__ = [
    "ExecutionStatus",
    "AgentInput",
    "AgentOutput",
    "WorkflowContext",
    "ExecutionContext",
]
