"""Agent metadata models.

The metadata is the contract the *platform* reads to reason about agents:
discovery, ranking, clarification questions, and (later) automatic workflow
generation. It is intentionally far richer than what runtime execution needs so
that a planner can compose agents without inspecting their code.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentKind(StrEnum):
    """Execution style of an agent. Does not change the interface."""

    LLM = "llm"
    RULE_BASED = "rule_based"
    HYBRID = "hybrid"


class IOFieldType(StrEnum):
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    OBJECT = "object"
    ARRAY = "array"
    BINARY = "binary"
    ANY = "any"


class IOField(BaseModel):
    """Describes a single input or output field of an agent.

    Used by the planner to match one agent's ``produced_outputs`` against the
    next agent's ``required_inputs`` when composing a workflow.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    type: IOFieldType = IOFieldType.ANY
    description: str = ""
    required: bool = True
    example: Any | None = None


class Capability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""


class ClarificationQuestion(BaseModel):
    """A question the platform may ask the user before enabling this agent."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    type: str = "text"  # text | choice | boolean | number
    choices: list[str] = Field(default_factory=list)
    required: bool = True
    maps_to: str | None = None  # configuration_parameter name this answer fills


class ConfigurationParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: IOFieldType = IOFieldType.STRING
    description: str = ""
    required: bool = False
    default: Any | None = None
    secret: bool = False


class TriggerCondition(BaseModel):
    """Declarative hint for when a planner should select this agent."""

    model_config = ConfigDict(extra="forbid")

    description: str
    when_keywords: list[str] = Field(default_factory=list)
    when_inputs_present: list[str] = Field(default_factory=list)


class WorkflowPattern(BaseModel):
    """A named, reusable chain this agent is known to participate in."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    sequence: list[str] = Field(default_factory=list)


class Integration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str  # e.g. "azure_openai", "azure_blob", "sql"
    description: str = ""
    required: bool = False


class AgentMetadata(BaseModel):
    """Full descriptor for an agent. Immutable at runtime."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_name: str = Field(..., description="Unique registry key, snake_case.")
    version: str = "0.1.0"
    category: str = "general"
    description: str = ""
    kind: AgentKind = AgentKind.RULE_BASED

    capabilities: list[Capability] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    business_use_cases: list[str] = Field(default_factory=list)

    required_inputs: list[IOField] = Field(default_factory=list)
    produced_outputs: list[IOField] = Field(default_factory=list)

    trigger_conditions: list[TriggerCondition] = Field(default_factory=list)

    compatible_agents: list[str] = Field(default_factory=list)
    enables_agents: list[str] = Field(default_factory=list)

    workflow_patterns: list[WorkflowPattern] = Field(default_factory=list)

    clarification_questions: list[ClarificationQuestion] = Field(default_factory=list)

    configuration_parameters: list[ConfigurationParameter] = Field(default_factory=list)

    tech_stack: list[str] = Field(default_factory=list)
    integrations: list[Integration] = Field(default_factory=list)

    def capability_names(self) -> set[str]:
        return {c.name for c in self.capabilities}

    def has_capability(self, name: str) -> bool:
        return name in self.capability_names()

    def required_input_names(self) -> set[str]:
        return {f.name for f in self.required_inputs if f.required}

    def produced_output_names(self) -> set[str]:
        return {f.name for f in self.produced_outputs}


__all__ = [
    "AgentKind",
    "IOFieldType",
    "IOField",
    "Capability",
    "ClarificationQuestion",
    "ConfigurationParameter",
    "TriggerCondition",
    "WorkflowPattern",
    "Integration",
    "AgentMetadata",
]
