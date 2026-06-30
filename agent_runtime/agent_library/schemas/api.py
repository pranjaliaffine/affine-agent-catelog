"""Pydantic request/response models for the FastAPI surface."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_library.base.metadata import AgentMetadata


class RunAgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: dict[str, Any] = Field(default_factory=dict)


class RunWorkflowRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Each item is an agent name or a WorkflowStep object.
    workflow: list[Any]
    input: dict[str, Any] = Field(default_factory=dict)
    raise_on_error: bool = False


class AgentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_name: str
    version: str
    category: str
    description: str
    kind: str
    capabilities: list[str]
    keywords: list[str]

    @classmethod
    def from_metadata(cls, md: AgentMetadata) -> "AgentSummary":
        return cls(
            agent_name=md.agent_name,
            version=md.version,
            category=md.category,
            description=md.description,
            kind=md.kind.value,
            capabilities=[c.name for c in md.capabilities],
            keywords=list(md.keywords),
        )


class AgentListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int
    agents: list[AgentSummary]


class HealthResponse(BaseModel):
    status: str = "ok"
    app: str
    environment: str
    registered_agents: int


__all__ = [
    "RunAgentRequest",
    "RunWorkflowRequest",
    "AgentSummary",
    "AgentListResponse",
    "HealthResponse",
]
