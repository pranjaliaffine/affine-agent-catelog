from __future__ import annotations

import pytest

from agent_library import (
    AgentExecutor,
    AgentInput,
    ExecutionStatus,
    WorkflowException,
    WorkflowExecutor,
    WorkflowStep,
)
from agent_library.executor.workflow import WorkflowStatus
from agent_library.shared.retry import RetryPolicy
from tests.fixtures.example_agents import FlakyAgent


async def test_executor_retry_recovers(context):
    FlakyAgent.fail_times = 2
    executor = AgentExecutor()
    policy = RetryPolicy(max_attempts=3, base_delay=0)
    out = await executor.run(FlakyAgent(), AgentInput.of(text="x"), context, policy=policy)
    assert out.status is ExecutionStatus.SUCCESS
    assert out.attempts == 3


async def test_executor_exhausts_and_returns_failure(context):
    FlakyAgent.fail_times = 5
    executor = AgentExecutor()
    policy = RetryPolicy(max_attempts=2, base_delay=0)
    out = await executor.run(FlakyAgent(), AgentInput.of(text="x"), context, policy=policy)
    assert out.status is ExecutionStatus.FAILED
    assert out.attempts == 2
    assert out.error is not None


async def test_workflow_chains_and_passes_context(registry, context):
    wf = WorkflowExecutor(registry)
    result = await wf.run(["uppercase", "reverse"], AgentInput.of(text="abc"), context)
    assert result.status is WorkflowStatus.SUCCESS
    # uppercase -> "ABC" then reverse -> "CBA"
    assert result.state["text_upper"] == "ABC"
    assert result.state["text_reversed"] == "CBA"
    assert [t.agent for t in result.trace] == ["uppercase", "reverse"]


async def test_workflow_unknown_agent_raises(registry, context):
    wf = WorkflowExecutor(registry)
    with pytest.raises(WorkflowException):
        await wf.run(["uppercase", "nope"], AgentInput.of(text="x"), context)


async def test_workflow_required_failure_stops(registry, context):
    FlakyAgent.fail_times = 99
    wf = WorkflowExecutor(registry)
    result = await wf.run(
        [WorkflowStep(agent="flaky"), "uppercase"],
        AgentInput.of(text="x"),
        context,
    )
    assert result.status is WorkflowStatus.FAILED
    assert result.failed_step == "flaky"
    # second step never ran
    assert [t.agent for t in result.trace] == ["flaky"]


async def test_workflow_optional_failure_continues(registry, context):
    FlakyAgent.fail_times = 99
    wf = WorkflowExecutor(registry)
    result = await wf.run(
        [WorkflowStep(agent="flaky", optional=True), "uppercase"],
        AgentInput.of(text="abc"),
        context,
    )
    assert result.status is WorkflowStatus.PARTIAL
    assert result.state["text_upper"] == "ABC"


async def test_workflow_raise_on_error(registry, context):
    FlakyAgent.fail_times = 99
    wf = WorkflowExecutor(registry)
    with pytest.raises(WorkflowException):
        await wf.run(["flaky"], AgentInput.of(text="x"), context, raise_on_error=True)
