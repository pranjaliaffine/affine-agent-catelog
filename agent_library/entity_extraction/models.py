"""Typed I/O models for the Entity Extraction Agent.

These models are the single source of truth for the agent's contract:
``schemas.py`` derives the framework ``IOField`` metadata from them and
``contract.py`` derives the composition contract from them.

Validation philosophy:

* Models are **strict on shape** (``extra="ignore"`` so stray LLM keys are
  dropped, not fatal) and **constrained on values** (percentages 0–100,
  confidence 0–1). We deliberately do *not* enable global ``strict=True``: LLM
  JSON emits bare integers (``50``) for numeric fields and Pydantic's lax mode
  correctly widens ``int`` → ``float``. Enabling strict mode here would reject
  valid model output, so value constraints carry the load instead.
* The three output arrays are **required** (no default). The extraction prompt
  mandates all three keys (empty array if none found); a missing key signals a
  malformed LLM response and is surfaced as a failure rather than silently
  defaulted.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

# Shared model configuration for everything the LLM populates.
_LLM_MODEL_CONFIG = ConfigDict(extra="ignore", str_strip_whitespace=True)


class Entity(BaseModel):
    """A legal entity or natural person extracted from a KYC document."""

    model_config = _LLM_MODEL_CONFIG

    entity_id: str | None = Field(
        default=None,
        description="Stable identifier. Computed (SHA1) by the agent if absent.",
    )
    entity_name: str = Field(..., min_length=1, description="Legal/registered name.")
    entity_type: str | None = Field(
        default=None,
        description="e.g. corporation, llc, trust, partnership, individual.",
    )
    jurisdiction: str | None = Field(
        default=None, description="Country/state of incorporation or residence."
    )
    incorporation_date: str | None = Field(
        default=None, description="ISO-8601 date string if stated; else null."
    )
    registered_address: str | None = Field(default=None)
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Extraction confidence 0–1."
    )


class OwnershipRelationship(BaseModel):
    """A directed ownership/control edge between two entities."""

    model_config = _LLM_MODEL_CONFIG

    relationship_id: str | None = Field(default=None)
    # The LLM links by name; the agent resolves these to deterministic IDs.
    parent_entity_name: str = Field(..., min_length=1)
    child_entity_name: str = Field(..., min_length=1)
    parent_entity_id: str | None = Field(default=None)
    child_entity_id: str | None = Field(default=None)
    ownership_percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    control_type: str | None = Field(
        default=None, description="e.g. direct, indirect, voting, beneficial."
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class UBO(BaseModel):
    """An Ultimate Beneficial Owner (natural person)."""

    model_config = _LLM_MODEL_CONFIG

    ubo_id: str | None = Field(default=None)
    full_name: str = Field(..., min_length=1)
    nationality: str | None = Field(default=None)
    ownership_percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    passport_number: str | None = Field(default=None)
    linked_entities: list[str] = Field(
        default_factory=list, description="Entity names this person is linked to."
    )
    linked_entity_ids: list[str] = Field(
        default_factory=list, description="Resolved entity IDs (computed by agent)."
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class EntityExtractionResponse(BaseModel):
    """Structured extraction result — the agent's produced output."""

    model_config = ConfigDict(extra="ignore")

    entities: list[Entity] = Field(...)
    ownership_relationships: list[OwnershipRelationship] = Field(...)
    ubo_registry: list[UBO] = Field(...)
    extraction_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Overall confidence in the extraction, 0–1.",
    )


class EntityExtractionRequest(BaseModel):
    """Validated input contract for the agent."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    document_text: str = Field(
        ...,
        min_length=1,
        description="Plain text of the KYC document (extracted upstream).",
    )
    filename: str | None = Field(default=None, description="Original filename.")
    source_document_id: str | None = Field(
        default=None, description="Caller-supplied document identifier, if any."
    )


__all__ = [
    "Entity",
    "OwnershipRelationship",
    "UBO",
    "EntityExtractionResponse",
    "EntityExtractionRequest",
]
