"""Workflow execution engine.

Runs an ordered chain of agents, threading a shared ``WorkflowContext`` through
each step:

    Agent A  ->  Agent B  ->  Agent C

Each agent's validated output is merged into the running state and becomes input
to the next agent. Steps may be plain agent names or richer ``WorkflowStep``
objects controlling retries, optionality, and input remapping. Failures of
required steps stop the chain; optional steps are skipped over.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field

from agent_library.base.contracts import (
    AgentInput,
    AgentOutput,
    ExecutionContext,
    ExecutionStatus,
    WorkflowContext,
)
from agent_library.base.exceptions import WorkflowException
from agent_library.executor.executor import AgentExecutor
from agent_library.registry.registry import AgentRegistry
from agent_library.shared.logging import get_logger, log_workflow_event
from agent_library.shared.retry import RetryPolicy

WorkflowSpec = Sequence["str | WorkflowStep | dict[str, Any]"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class WorkflowStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"  # finished, but one or more optional steps failed


class WorkflowStep(BaseModel):
    """A single step in a workflow."""

    model_config = ConfigDict(extra="forbid")

    agent: str
    optional: bool = False
    max_attempts: int = 1
    base_delay: float = 0.5
    #: Maps the next agent's input keys <- running state keys. Empty => full state.
    input_map: dict[str, str] = Field(default_factory=dict)

    def retry_policy(self) -> RetryPolicy:
        from agent_library.base.exceptions import AgentException

        return RetryPolicy(
            max_attempts=self.max_attempts,
            base_delay=self.base_delay,
            retry_on=(AgentException,),
        )

    def build_input(self, state: dict[str, Any], source: str | None) -> AgentInput:
        if self.input_map:
            data = {dst: state.get(src) for dst, src in self.input_map.items()}
        else:
            data = dict(state)
        return AgentInput(data=data, source_agent=source)


class StepTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: str
    status: ExecutionStatus
    attempts: int
    duration_ms: float
    error: dict[str, Any] | None = None


class WorkflowResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow_id: str
    status: WorkflowStatus
    outputs: list[AgentOutput] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)
    trace: list[StepTrace] = Field(default_factory=list)
    failed_step: str | None = None
    started_at: datetime
    finished_at: datetime
    duration_ms: float

    @property
    def ok(self) -> bool:
        return self.status is WorkflowStatus.SUCCESS


class WorkflowExecutor:
    """Executes a sequence of agents with shared, forward-merged context."""

    def __init__(
        self,
        registry: AgentRegistry,
        executor: AgentExecutor | None = None,
        logger=None,  # noqa: ANN001
    ) -> None:
        self._registry = registry
        self._executor = executor or AgentExecutor(logger=logger)
        self._logger = logger or get_logger("agent_library.workflow")

    @staticmethod
    def _normalise(spec: WorkflowSpec) -> list[WorkflowStep]:
        steps: list[WorkflowStep] = []
        for item in spec:
            if isinstance(item, WorkflowStep):
                steps.append(item)
            elif isinstance(item, str):
                steps.append(WorkflowStep(agent=item))
            elif isinstance(item, dict):
                steps.append(WorkflowStep.model_validate(item))
            else:
                raise WorkflowException(f"Invalid workflow step: {item!r}")
        if not steps:
            raise WorkflowException("Workflow must contain at least one step.")
        return steps

    async def run(
        self,
        workflow: WorkflowSpec,
        initial_input: AgentInput | dict[str, Any] | None,
        context: ExecutionContext,
        *,
        raise_on_error: bool = False,
    ) -> WorkflowResult:
        steps = self._normalise(workflow)

        # Validate every referenced agent up front (fail fast on typos).
        missing = [s.agent for s in steps if s.agent not in self._registry]
        if missing:
            raise WorkflowException(
                f"Unknown agent(s) in workflow: {', '.join(missing)}",
                workflow_id=context.workflow_id,
            )

        seed = initial_input.data if isinstance(initial_input, AgentInput) else (initial_input or {})
        wf_ctx = WorkflowContext(
            workflow_id=context.workflow_id or "wf",
            correlation_id=context.correlation_id,
            state=dict(seed),
        )
        run_ctx = context.child(workflow=wf_ctx, workflow_id=wf_ctx.workflow_id)

        started = _utcnow()
        log_workflow_event(
            self._logger,
            "workflow.start",
            wf_ctx.workflow_id,
            steps=[s.agent for s in steps],
        )

        status = WorkflowStatus.SUCCESS
        failed_step: str | None = None
        trace: list[StepTrace] = []
        last_agent: str | None = None

        for step in steps:
            agent = self._registry.create(step.agent, run_ctx)
            step_input = step.build_input(wf_ctx.state, last_agent)
            output = await self._executor.run(
                agent,
                step_input,
                run_ctx,
                policy=step.retry_policy(),
                raise_on_error=False,
            )
            wf_ctx.record(output)
            trace.append(
                StepTrace(
                    agent=step.agent,
                    status=output.status,
                    attempts=output.attempts,
                    duration_ms=output.duration_ms,
                    error=output.error,
                )
            )

            if output.status is ExecutionStatus.FAILED:
                if step.optional:
                    status = WorkflowStatus.PARTIAL
                    log_workflow_event(
                        self._logger,
                        "workflow.step.skipped",
                        wf_ctx.workflow_id,
                        agent=step.agent,
                    )
                    continue
                status = WorkflowStatus.FAILED
                failed_step = step.agent
                log_workflow_event(
                    self._logger,
                    "workflow.failed",
                    wf_ctx.workflow_id,
                    agent=step.agent,
                )
                break

            last_agent = step.agent

        finished = _utcnow()
        log_workflow_event(
            self._logger,
            "workflow.finish",
            wf_ctx.workflow_id,
            status=status.value,
        )

        result = WorkflowResult(
            workflow_id=wf_ctx.workflow_id,
            status=status,
            outputs=wf_ctx.history,
            state=wf_ctx.state,
            trace=trace,
            failed_step=failed_step,
            started_at=started,
            finished_at=finished,
            duration_ms=(finished - started).total_seconds() * 1000.0,
        )

        if status is WorkflowStatus.FAILED and raise_on_error:
            raise WorkflowException(
                f"Workflow '{wf_ctx.workflow_id}' failed at step '{failed_step}'.",
                workflow_id=wf_ctx.workflow_id,
                failed_step=failed_step,
            )
        return result


__all__ = [
    "WorkflowExecutor",
    "WorkflowStep",
    "WorkflowResult",
    "WorkflowStatus",
    "StepTrace",
    "WorkflowSpec",
]
