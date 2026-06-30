"""Single-agent execution with retry, tracing, and uniform failure handling.

``AgentExecutor`` wraps ``BaseAgent.run`` with a retry policy and converts any
exhausted failure into a failed ``AgentOutput`` (or re-raises as
``ExecutionException`` when ``raise_on_error`` is set). It is the single place
that owns retry semantics, keeping agents themselves single-attempt and simple.
"""

from __future__ import annotations

from datetime import datetime, timezone

from agent_library.base.agent import BaseAgent
from agent_library.base.contracts import (
    AgentInput,
    AgentOutput,
    ExecutionContext,
    ExecutionStatus,
)
from agent_library.base.exceptions import (
    AgentException,
    AgentFrameworkError,
    ExecutionException,
    ValidationException,
)
from agent_library.shared.logging import (
    get_logger,
    log_agent_finish,
    log_agent_start,
    log_error,
)
from agent_library.shared.retry import RetryPolicy, retry_async


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


#: Validation errors are deterministic; only retry transient execution failures.
DEFAULT_RETRY = RetryPolicy(max_attempts=1, retry_on=(AgentException,))


class AgentExecutor:
    def __init__(self, logger=None) -> None:  # noqa: ANN001 - std logger
        self._logger = logger or get_logger("agent_library.executor")

    async def run(
        self,
        agent: BaseAgent,
        agent_input: AgentInput,
        context: ExecutionContext,
        *,
        policy: RetryPolicy = DEFAULT_RETRY,
        raise_on_error: bool = False,
    ) -> AgentOutput:
        name = type(agent).metadata.agent_name
        attempts = 0
        started = _utcnow()
        log_agent_start(
            self._logger,
            name,
            correlation_id=context.correlation_id,
            workflow_id=context.workflow_id,
        )

        async def attempt() -> AgentOutput:
            nonlocal attempts
            attempts += 1
            return await agent.run(agent_input, context.child(attempt=attempts))

        def _on_retry(n: int, exc: BaseException) -> None:
            self._logger.warning(
                "agent.retry",
                extra={
                    "event": "agent.retry",
                    "agent": name,
                    "attempt": n,
                    "error": str(exc),
                    "correlation_id": context.correlation_id,
                },
            )

        try:
            output = await retry_async(attempt, policy, on_retry=_on_retry)
            output.attempts = attempts
            log_agent_finish(
                self._logger,
                name,
                status=output.status.value,
                duration_ms=output.duration_ms,
                attempts=attempts,
                correlation_id=context.correlation_id,
            )
            return output
        except (ValidationException, AgentException, AgentFrameworkError) as exc:
            failure = self._failure(name, exc, attempts, started)
            log_error(
                self._logger,
                "agent.failed",
                agent=name,
                attempts=attempts,
                correlation_id=context.correlation_id,
                error=str(exc),
            )
            if raise_on_error:
                raise ExecutionException(
                    f"Agent '{name}' failed after {attempts} attempt(s).",
                    agent=name,
                    attempts=attempts,
                    cause=exc,
                ) from exc
            return failure

    @staticmethod
    def _failure(
        name: str, exc: BaseException, attempts: int, started: datetime
    ) -> AgentOutput:
        finished = _utcnow()
        err = (
            exc.to_dict()
            if isinstance(exc, AgentFrameworkError)
            else {"error": type(exc).__name__, "message": str(exc)}
        )
        return AgentOutput(
            agent=name,
            status=ExecutionStatus.FAILED,
            data={},
            error=err,
            attempts=attempts,
            started_at=started,
            finished_at=finished,
            duration_ms=(finished - started).total_seconds() * 1000.0,
        )


__all__ = ["AgentExecutor", "DEFAULT_RETRY"]
