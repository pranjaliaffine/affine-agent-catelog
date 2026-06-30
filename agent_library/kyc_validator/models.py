"""Typed models for the KYC Policy Completeness Validator.

This module is the single source of truth for the agent's contract. It holds:

* the **consumed** upstream shapes (entities / ownership / UBOs) as *local* typed
  models — the validator does not import the Entity Extraction package. Wiring
  compatibility is guaranteed by the semantic types in ``contract.json``, not by
  a Python import, so the agent stays reusable and copy-portable.
* the **policy schema** (``KYCPolicy`` and friends) used by the deterministic
  ``policy_engine``.
* the **LLM mapping** output (``PolicyFieldMapping``) — the only thing the model
  produces; all pass/fail logic is deterministic.
* the **findings** and the **request/response** contracts.

No generic ``dict[str, Any]`` anywhere: every structured value is a typed model.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["blocking", "warning", "info"]
PolicyRule = Literal["required", "required_if", "must_be_declared"]
GapType = Literal[
    "allowed_values", "field_dependency", "must_be_declared", "invalid_value"
]

_LENIENT = ConfigDict(extra="ignore", str_strip_whitespace=True)


# --------------------------------------------------------------------------- #
# Consumed upstream shapes (from the Entity Extraction Agent)
# --------------------------------------------------------------------------- #
class ExtractedEntity(BaseModel):
    model_config = _LENIENT

    entity_id: str | None = None
    entity_name: str = Field(..., min_length=1)
    entity_type: str | None = None
    jurisdiction: str | None = None
    incorporation_date: str | None = None
    registered_address: str | None = None


class ExtractedOwnership(BaseModel):
    model_config = _LENIENT

    parent_entity_id: str | None = None
    child_entity_id: str | None = None
    parent_entity_name: str | None = None
    child_entity_name: str | None = None
    ownership_percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    control_type: str | None = None


class ExtractedUBO(BaseModel):
    model_config = _LENIENT

    ubo_id: str | None = None
    full_name: str = Field(..., min_length=1)
    nationality: str | None = None
    ownership_percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    passport_number: str | None = None
    linked_entities: list[str] = Field(default_factory=list)
    linked_entity_ids: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Policy schema (consumed by the deterministic engine)
# --------------------------------------------------------------------------- #
class RequiredIfRule(BaseModel):
    """``field`` becomes required when ``when`` equals one of ``equals``.

    ``when`` may name a context attribute (``jurisdiction``, ``onboarding_type``,
    ``client_type``) or another policy field.
    """

    model_config = ConfigDict(extra="ignore")

    when: str
    equals: list[str] = Field(default_factory=list)


class PolicyField(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    description: str = ""
    required: bool = False
    required_if: list[RequiredIfRule] = Field(default_factory=list)
    must_be_declared: bool = False
    allowed_values: list[str] | None = None
    field_dependencies: list[str] = Field(default_factory=list)
    severity: Severity = "blocking"
    applies_to_client_types: list[str] | None = None
    applies_to_onboarding_types: list[str] | None = None


class KYCPolicy(BaseModel):
    model_config = ConfigDict(extra="ignore")

    policy_name: str = "kyc_ingestion_policy"
    version: str = "2026-03"
    fields: list[PolicyField] = Field(default_factory=list)

    def field_by_name(self, name: str) -> PolicyField | None:
        return next((f for f in self.fields if f.name == name), None)


class PolicyContext(BaseModel):
    """Runtime context that scopes/triggers conditional policy rules."""

    model_config = ConfigDict(extra="ignore")

    jurisdiction: str | None = None
    onboarding_type: str | None = None
    client_type: str | None = None


# --------------------------------------------------------------------------- #
# LLM mapping output (the model's ONLY responsibility)
# --------------------------------------------------------------------------- #
class PolicyFieldExtraction(BaseModel):
    """How a single policy field maps to evidence in the inputs."""

    model_config = ConfigDict(extra="ignore")

    present: bool = False
    value: str | None = None
    evidence: str | None = Field(
        default=None, description="Quote/locator supporting the value."
    )
    source: Literal["document", "extraction", "inferred", "absent"] = "absent"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class PolicyFieldMapping(BaseModel):
    """Structured output returned by the LLM."""

    model_config = ConfigDict(extra="ignore")

    extracted_policy_fields: dict[str, PolicyFieldExtraction] = Field(
        default_factory=dict
    )


# --------------------------------------------------------------------------- #
# Findings (produced by the deterministic engine)
# --------------------------------------------------------------------------- #
class ValidationFinding(BaseModel):
    """Granular per-field evaluation outcome (engine-internal + auditable)."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    rule_applied: str
    passed: bool
    severity: Severity
    message: str


class MissingItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_name: str
    rule: PolicyRule
    severity: Severity
    description: str


class ComplianceGap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_name: str
    gap_type: GapType
    severity: Severity
    detail: str


class PolicyEvaluation(BaseModel):
    """Complete deterministic evaluation result from the policy engine."""

    model_config = ConfigDict(extra="forbid")

    is_blocking: bool
    reason: str
    missing_items: list[MissingItem] = Field(default_factory=list)
    compliance_gaps: list[ComplianceGap] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    findings: list[ValidationFinding] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Agent request / response contracts
# --------------------------------------------------------------------------- #
class KYCValidationRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    entities: list[ExtractedEntity] = Field(...)
    ownership_relationships: list[ExtractedOwnership] = Field(...)
    ubo_registry: list[ExtractedUBO] = Field(...)
    source_document_text: str | None = Field(
        default=None, description="Original document text for evidence mapping."
    )
    kyc_policy: KYCPolicy | None = Field(
        default=None, description="Policy to validate against; default loaded if absent."
    )
    jurisdiction: str | None = None
    onboarding_type: str | None = None
    client_type: str | None = None


class KYCValidationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_blocking: bool
    missing_items: list[MissingItem] = Field(default_factory=list)
    reason: str = ""
    extracted_policy_fields: dict[str, PolicyFieldExtraction] = Field(
        default_factory=dict
    )
    compliance_gaps: list[ComplianceGap] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


__all__ = [
    "Severity",
    "PolicyRule",
    "GapType",
    "ExtractedEntity",
    "ExtractedOwnership",
    "ExtractedUBO",
    "RequiredIfRule",
    "PolicyField",
    "KYCPolicy",
    "PolicyContext",
    "PolicyFieldExtraction",
    "PolicyFieldMapping",
    "ValidationFinding",
    "MissingItem",
    "ComplianceGap",
    "PolicyEvaluation",
    "KYCValidationRequest",
    "KYCValidationResponse",
]
