from __future__ import annotations

import pytest

from agent_library import (
    AgentInput,
    AgentMetadata,
    ExecutionStatus,
    RegistryException,
    RuleBasedAgent,
    ValidationException,
)
from tests.fixtures.example_agents import GreetingAgent, UpperCaseAgent


async def test_lifecycle_success(context):
    agent = UpperCaseAgent()
    out = await agent.run(AgentInput.of(text="abu dhabi"), context)
    assert out.status is ExecutionStatus.SUCCESS
    assert out.data == {"text_upper": "ABU DHABI"}
    assert out.duration_ms >= 0
    assert out.agent == "uppercase"


async def test_input_validation_failure_is_wrapped(context):
    agent = UpperCaseAgent()
    with pytest.raises(ValidationException) as ei:
        await agent.run(AgentInput.of(wrong="x"), context)
    assert ei.value.phase == "input"
    assert ei.value.agent == "uppercase"


async def test_llm_agent_uses_injected_client(context, stub_llm):
    agent = GreetingAgent()
    out = await agent.run(AgentInput.of(text="Satyam"), context)
    assert out.data["greeting"] == "Hello there!"
    assert stub_llm.calls  # the stub recorded the call


async def test_get_metadata(context):
    md = await UpperCaseAgent().get_metadata()
    assert isinstance(md, AgentMetadata)
    assert md.agent_name == "uppercase"
    assert md.has_capability("text_transform")


def test_missing_metadata_raises_at_class_creation():
    with pytest.raises(RegistryException):

        class BadAgent(RuleBasedAgent):  # no metadata -> should fail
            async def validate_input(self, agent_input):  # noqa: ANN001
                return agent_input

            async def execute(self, payload, context):  # noqa: ANN001
                return {}

            async def validate_output(self, result):  # noqa: ANN001
                return {}
