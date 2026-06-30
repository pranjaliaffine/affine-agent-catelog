"""Exception hierarchy for the agent framework.

All framework-raised errors derive from :class:`AgentFrameworkError`, which lets
callers catch everything the framework throws with a single ``except`` while
still allowing fine-grained handling of specific failure modes.
"""

from __future__ import annotations

from typing import Any


class AgentFrameworkError(Exception):
    """Root of every framework exception.

    Carries an optional machine-readable ``details`` mapping so structured
    logging and API layers can serialise context without string parsing.
    """

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": type(self).__name__,
            "message": self.message,
            "details": self.details,
        }


class AgentException(AgentFrameworkError):
    """Raised by an agent for domain/runtime failures inside ``execute``."""

    def __init__(
        self,
        message: str,
        *,
        agent: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.agent = agent
        if agent:
            self.details.setdefault("agent", agent)


class ValidationException(AgentFrameworkError):
    """Input or output failed schema validation."""

    def __init__(
        self,
        message: str,
        *,
        phase: str = "input",
        agent: str | None = None,
        errors: Any | None = None,
    ) -> None:
        super().__init__(message, details={"phase": phase, "agent": agent, "errors": errors})
        self.phase = phase
        self.agent = agent
        self.errors = errors


class ExecutionException(AgentFrameworkError):
    """An agent failed to execute after exhausting its retry policy."""

    def __init__(
        self,
        message: str,
        *,
        agent: str | None = None,
        attempts: int = 0,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message, details={"agent": agent, "attempts": attempts})
        self.agent = agent
        self.attempts = attempts
        if cause is not None:
            self.__cause__ = cause


class RegistryException(AgentFrameworkError):
    """Agent registration or lookup failure."""


class WorkflowException(AgentFrameworkError):
    """A workflow could not be executed to completion."""

    def __init__(
        self,
        message: str,
        *,
        workflow_id: str | None = None,
        failed_step: str | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message, details={"workflow_id": workflow_id, "failed_step": failed_step}
        )
        self.workflow_id = workflow_id
        self.failed_step = failed_step
        if cause is not None:
            self.__cause__ = cause


__all__ = [
    "AgentFrameworkError",
    "AgentException",
    "ValidationException",
    "ExecutionException",
    "RegistryException",
    "WorkflowException",
]
