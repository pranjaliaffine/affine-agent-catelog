"""Composition contract for the KYC Policy Completeness Validator.

Follows the established Template/Entity-Extraction ``contract.py`` pattern and
adds the explicitly-required fields for this agent: ``compatible_agents``,
``consumes``, ``produces``, and ``workflow_position`` (additive — the established
fields are unchanged). Generated into ``contract.json`` (kept in sync by a test).

This agent **depends on** the Entity Extraction Agent: it consumes
``kyc.entities`` / ``kyc.ownership_relationships`` / ``kyc.ubo_registry`` and
gates the downstream email-drafter / UBO-analysis / risk-scoring agents.
"""

from __future__ import annotations

from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

from agent_library import AgentKind, IOFieldType

from agent_library.kyc_validator.agent import KYCPolicyCompletenessValidator

CONTRACT_VERSION = "1.1"

SEMANTIC_TYPES: dict[str, str] = {
    # consumed (from Entity Extraction Agent)
    "entities": "kyc.entities",
    "ownership_relationships": "kyc.ownership_relationships",
    "ubo_registry": "kyc.ubo_registry",
    "source_document_text": "document.text",
    "kyc_policy": "kyc.policy",
    "jurisdiction": "kyc.jurisdiction",
    "onboarding_type": "kyc.onboarding_type",
    "client_type": "kyc.client_type",
    # produced
    "is_blocking": "kyc.is_blocking",
    "missing_items": "kyc.missing_items",
    "reason": "kyc.block_reason",
    "extracted_policy_fields": "kyc.policy_fields",
    "compliance_gaps": "kyc.compliance_gaps",
    "recommendations": "kyc.recommendations",
}

IS_IDEMPOTENT = True  # deterministic engine; LLM mapping at temperature 0
HAS_SIDE_EFFECTS = False
WORKFLOW_POSITION = "validation_gate"  # runs after extraction, gates downstream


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
    """Composition contract for the Workflow Composer & Repository Generator."""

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

    # Explicit composition fields required for this agent.
    depends_on: list[str] = Field(default_factory=list)
    enables: list[str] = Field(default_factory=list)
    compatible_agents: list[str] = Field(default_factory=list)
    consumes: list[str] = Field(default_factory=list)  # semantic types in
    produces: list[str] = Field(default_factory=list)  # semantic types out
    workflow_position: str = ""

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
    md = KYCPolicyCompletenessValidator.metadata
    inputs = _to_fields(md.required_inputs)
    outputs = _to_fields(md.produced_outputs)
    consumes = sorted({f.semantic_type for f in inputs if f.semantic_type})
    produces = sorted({f.semantic_type for f in outputs if f.semantic_type})
    return AgentContract(
        contract_version=CONTRACT_VERSION,
        agent_name=md.agent_name,
        version=md.version,
        category=md.category,
        kind=md.kind,
        entrypoint=f"{KYCPolicyCompletenessValidator.__module__}:{KYCPolicyCompletenessValidator.__qualname__}",
        registry_name=md.agent_name,
        inputs=inputs,
        outputs=outputs,
        depends_on=["entity_extraction"],
        enables=list(md.enables_agents),
        compatible_agents=list(md.compatible_agents),
        consumes=consumes,
        produces=produces,
        workflow_position=WORKFLOW_POSITION,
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
    "WORKFLOW_POSITION",
]
