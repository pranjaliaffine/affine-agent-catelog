"""Example agents for tests and as reference implementations.

These demonstrate the two agent styles against the same interface:
``UpperCaseAgent`` (deterministic) and ``GreetingAgent`` (LLM-backed). They are
also used by loader/discovery tests.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from agent_library import (
    AgentInput,
    AgentKind,
    AgentMetadata,
    Capability,
    ExecutionContext,
    IOField,
    IOFieldType,
    LLMAgent,
    RuleBasedAgent,
    ValidationException,
)


class _TextIn(BaseModel):
    text: str


class UpperCaseAgent(RuleBasedAgent[_TextIn]):
    """Uppercases ``text`` -> ``text_upper`` (deterministic)."""

    metadata = AgentMetadata(
        agent_name="uppercase",
        category="text",
        kind=AgentKind.RULE_BASED,
        description="Uppercases the input text.",
        capabilities=[Capability(name="text_transform")],
        keywords=["text", "transform"],
        required_inputs=[IOField(name="text", type=IOFieldType.STRING)],
        produced_outputs=[IOField(name="text_upper", type=IOFieldType.STRING)],
    )

    async def validate_input(self, agent_input: AgentInput) -> _TextIn:
        return _TextIn.model_validate(agent_input.data)

    async def execute(self, payload: _TextIn, context: ExecutionContext) -> dict[str, Any]:
        return {"text_upper": payload.text.upper()}

    async def validate_output(self, result: Any) -> dict[str, Any]:
        return dict(result)


class ReverseAgent(RuleBasedAgent[_TextIn]):
    """Reverses ``text_upper`` -> ``text_reversed``; chains after UpperCaseAgent."""

    metadata = AgentMetadata(
        agent_name="reverse",
        category="text",
        kind=AgentKind.RULE_BASED,
        description="Reverses text.",
        capabilities=[Capability(name="text_transform")],
        keywords=["text", "reverse"],
        required_inputs=[IOField(name="text_upper", type=IOFieldType.STRING)],
        produced_outputs=[IOField(name="text_reversed", type=IOFieldType.STRING)],
        compatible_agents=["uppercase"],
    )

    async def validate_input(self, agent_input: AgentInput) -> _TextIn:
        value = agent_input.get("text_upper")
        if not isinstance(value, str):
            raise ValidationException("missing 'text_upper'", phase="input", agent="reverse")
        return _TextIn(text=value)

    async def execute(self, payload: _TextIn, context: ExecutionContext) -> dict[str, Any]:
        return {"text_reversed": payload.text[::-1]}

    async def validate_output(self, result: Any) -> dict[str, Any]:
        return dict(result)


class FlakyAgent(RuleBasedAgent[_TextIn]):
    """Fails the first N execute calls; used to test retry semantics."""

    fail_times = 1
    _calls = 0

    metadata = AgentMetadata(
        agent_name="flaky",
        category="test",
        description="Fails a configurable number of times then succeeds.",
        required_inputs=[IOField(name="text", type=IOFieldType.STRING)],
        produced_outputs=[IOField(name="done", type=IOFieldType.BOOLEAN)],
    )

    async def validate_input(self, agent_input: AgentInput) -> _TextIn:
        return _TextIn.model_validate(agent_input.data)

    async def execute(self, payload: _TextIn, context: ExecutionContext) -> dict[str, Any]:
        type(self)._calls += 1
        if type(self)._calls <= type(self).fail_times:
            raise RuntimeError("transient failure")
        return {"done": True}

    async def validate_output(self, result: Any) -> dict[str, Any]:
        return dict(result)


class GreetingAgent(LLMAgent[_TextIn]):
    """LLM-backed agent; uses the injected (stub in tests) LLM client."""

    metadata = AgentMetadata(
        agent_name="greeting",
        category="nlp",
        kind=AgentKind.LLM,
        description="Generates a greeting for a name.",
        capabilities=[Capability(name="text_generation")],
        keywords=["greeting", "llm"],
        required_inputs=[IOField(name="text", type=IOFieldType.STRING)],
        produced_outputs=[IOField(name="greeting", type=IOFieldType.STRING)],
    )

    async def validate_input(self, agent_input: AgentInput) -> _TextIn:
        return _TextIn.model_validate(agent_input.data)

    async def execute(self, payload: _TextIn, context: ExecutionContext) -> dict[str, Any]:
        text = await self.complete(
            context,
            system="You are a greeter.",
            prompt=f"Greet {payload.text}",
        )
        return {"greeting": text}

    async def validate_output(self, result: Any) -> dict[str, Any]:
        return dict(result)
