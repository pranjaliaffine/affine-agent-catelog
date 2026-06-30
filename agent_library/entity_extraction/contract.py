"""Composition contract for the Workflow Composer & Repository Generator.

Same pattern as the golden template's ``contract.py``: a typed projection of the
agent's metadata plus a canonical **semantic-type vocabulary** so agents wire by
meaning, not by field name. Generated into ``contract.json`` (kept in sync by a
test).
"""

from __future__ import annotations

from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

from agent_library import AgentKind, IOFieldType

from agent_library.entity_extraction.agent import EntityExtractionAgent

CONTRACT_VERSION = "1.1"

#: Canonical vocabulary: local field name -> semantic type. The only hand-kept
#: wiring input; everything else is derived from the models/metadata.
SEMANTIC_TYPES: dict[str, str] = {
    # inputs
    "document_text": "document.text",
    "filename": "document.filename",
    "source_document_id": "document.source_id",
    # outputs
    "entities": "kyc.entities",
    "ownership_relationships": "kyc.ownership_relationships",
    "ubo_registry": "kyc.ubo_registry",
    "extraction_confidence": "kyc.extraction_confidence",
}

#: Composition properties the runtime doesn't need but the planner does.
IS_IDEMPOTENT = True  # temperature 0 + deterministic IDs ⇒ safe to retry
HAS_SIDE_EFFECTS = False  # persistence is a downstream agent's job


class ContractField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: IOFieldType
    semantic_type: str | None = None
    required: bool = True
    description: str = ""
    example: Any | None = None


class RetryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_attempts: int = 1
    base_delay: float = 0.5


class AgentContract(BaseModel):
    """Everything the Workflow Composer needs about this agent."""

    model_config = ConfigDict(extra="forbid")

    contract_version: str = CONTRACT_VERSION
    agent_name: str
    version: str
    category: str
    kind: AgentKind

    entrypoint: str
    registry_name: str

    inputs: list[ContractField] = Field(default_factory=list)
    outputs: list[ContractField] = Field(default_factory=list)

    depends_on: list[str] = Field(default_factory=list)
    enables: list[str] = Field(default_factory=list)

    idempotent: bool = True
    side_effects: bool = False
    default_retry: RetryConfig = Field(default_factory=RetryConfig)

    # ----- composer-facing helpers ------------------------------------- #
    def produced_semantic_types(self) -> set[str]:
        return {f.semantic_type for f in self.outputs if f.semantic_type}

    def consumed_semantic_types(self) -> set[str]:
        return {f.semantic_type for f in self.inputs if f.semantic_type}

    def required_input_fields(self) -> list[ContractField]:
        return [f for f in self.inputs if f.required]

    def unsatisfied_inputs(self, available: set[str]) -> list[ContractField]:
        return [
            f
            for f in self.required_input_fields()
            if f.semantic_type is None or f.semantic_type not in available
        ]

    def can_follow(self, producers: Iterable["AgentContract"]) -> bool:
        available: set[str] = set()
        for p in producers:
            available |= p.produced_semantic_types()
        return not self.unsatisfied_inputs(available)

    def input_map_from(self, producers: Iterable["AgentContract"]) -> dict[str, str]:
        by_semantic: dict[str, str] = {}
        for p in producers:
            for out in p.outputs:
                if out.semantic_type:
                    by_semantic[out.semantic_type] = out.name
        mapping: dict[str, str] = {}
        for f in self.inputs:
            if f.semantic_type and f.semantic_type in by_semantic:
                mapping[f.name] = by_semantic[f.semantic_type]
        return mapping


def _to_fields(io_fields) -> list[ContractField]:  # noqa: ANN001
    return [
        ContractField(
            name=f.name,
            type=f.type,
            semantic_type=SEMANTIC_TYPES.get(f.name),
            required=f.required,
            description=f.description,
            example=f.example,
        )
        for f in io_fields
    ]


def build_contract() -> AgentContract:
    md = EntityExtractionAgent.metadata
    return AgentContract(
        contract_version=CONTRACT_VERSION,
        agent_name=md.agent_name,
        version=md.version,
        category=md.category,
        kind=md.kind,
        entrypoint=f"{EntityExtractionAgent.__module__}:{EntityExtractionAgent.__qualname__}",
        registry_name=md.agent_name,
        inputs=_to_fields(md.required_inputs),
        outputs=_to_fields(md.produced_outputs),
        depends_on=[],
        enables=list(md.enables_agents),
        idempotent=IS_IDEMPOTENT,
        side_effects=HAS_SIDE_EFFECTS,
        default_retry=RetryConfig(max_attempts=2, base_delay=1.0),
    )


if __name__ == "__main__":
    import json
    from pathlib import Path

    out = Path(__file__).with_name("contract.json")
    out.write_text(json.dumps(build_contract().model_dump(mode="json"), indent=2) + "\n")
    print(f"wrote {out}")


__all__ = [
    "AgentContract",
    "ContractField",
    "RetryConfig",
    "build_contract",
    "SEMANTIC_TYPES",
    "CONTRACT_VERSION",
]
