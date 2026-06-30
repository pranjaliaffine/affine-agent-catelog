"""Composition contract for the Missing Information Email Drafter.

Follows the established ``contract.py`` pattern. Terminal agent: ``can_end``,
``depends_on`` the KYC validator. Consumes ``kyc.missing_items`` (required) plus
``kyc.block_reason`` / explanations; ``client_name`` etc. are optional context so
the agent wires cleanly straight after the validator.
"""

from __future__ import annotations

from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

from agent_library import AgentKind, IOFieldType

from agent_library.missing_information_email_drafter.agent import (
    MissingInformationEmailDrafter,
)

CONTRACT_VERSION = "1.1"

SEMANTIC_TYPES: dict[str, str] = {
    # consumed
    "missing_items": "kyc.missing_items",
    "reason": "kyc.block_reason",
    "missing_item_explanations": "kyc.missing_item_explanations",
    "client_name": "kyc.client_name",
    "source_doc": "document.source_id",
    "jurisdiction": "kyc.jurisdiction",
    "onboarding_type": "kyc.onboarding_type",
    "relationship_manager": "kyc.relationship_manager",
    "analyst_name": "kyc.analyst_name",
    # produced
    "subject": "email.subject",
    "body": "email.body",
    "requested_items": "email.requested_items",
    "compliance_summary": "email.compliance_summary",
    "review_required": "email.review_required",
}

IS_IDEMPOTENT = True
HAS_SIDE_EFFECTS = False


class WorkflowPosition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    can_start: bool = False
    can_end: bool = False
    preferred_stage: str = ""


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
    compatible_agents: list[str] = Field(default_factory=list)
    consumes: list[str] = Field(default_factory=list)
    produces: list[str] = Field(default_factory=list)
    workflow_position: WorkflowPosition = Field(default_factory=WorkflowPosition)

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
    md = MissingInformationEmailDrafter.metadata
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
        entrypoint=f"{MissingInformationEmailDrafter.__module__}:{MissingInformationEmailDrafter.__qualname__}",
        registry_name=md.agent_name,
        inputs=inputs,
        outputs=outputs,
        depends_on=["kyc_validator"],
        enables=list(md.enables_agents),
        compatible_agents=list(md.compatible_agents),
        consumes=consumes,
        produces=produces,
        workflow_position=WorkflowPosition(
            can_start=False, can_end=True, preferred_stage="client_communication"
        ),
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
    "WorkflowPosition",
    "build_contract",
    "SEMANTIC_TYPES",
    "CONTRACT_VERSION",
]
