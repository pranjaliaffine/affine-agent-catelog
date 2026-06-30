"""Typed models for the Missing Information Email Drafter.

Single source of truth for the agent's contract. Consumes the KYC validator's
``missing_items``/``reason`` (as locally-defined lenient shapes, so the agents
stay decoupled — wiring is guaranteed by the contract's semantic types). The LLM
drafts the email; ``EmailSubject``/``EmailBody`` deterministically enforce the
"plain text, no HTML" contract.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

_HTML_TAG = re.compile(r"<[^>]+>")
_LENIENT = ConfigDict(extra="ignore", str_strip_whitespace=True)


# --------------------------------------------------------------------------- #
# Consumed upstream shape (from the KYC validator)
# --------------------------------------------------------------------------- #
class MissingItemInput(BaseModel):
    """A single missing item as produced by the KYC validator."""

    model_config = _LENIENT

    field_name: str = Field(..., min_length=1)
    description: str | None = None
    rule: str | None = None
    severity: str | None = None


# --------------------------------------------------------------------------- #
# Output building blocks
# --------------------------------------------------------------------------- #
class EmailSubject(BaseModel):
    """Validated subject line: single line, bounded length, plain text."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=200)

    @field_validator("text")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = _HTML_TAG.sub("", v)
        v = v.replace("\n", " ").replace("\r", " ").strip()
        return re.sub(r"\s+", " ", v)


class EmailBody(BaseModel):
    """Validated plain-text body. HTML tags are stripped, not rendered."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def _strip_html(cls, v: str) -> str:
        v = _HTML_TAG.sub("", v)
        v = v.replace("\r\n", "\n").replace("\r", "\n")
        return re.sub(r"\n{3,}", "\n\n", v).strip()


class MissingItemRequest(BaseModel):
    """A client-facing request derived from a missing item."""

    model_config = ConfigDict(extra="ignore")

    field_name: str
    request_text: str = Field(..., min_length=1)
    reason: str | None = None


class EmailDraft(BaseModel):
    """Structured output returned by the LLM."""

    model_config = ConfigDict(extra="ignore")

    subject: str = Field(default="", min_length=0)
    body: str = Field(default="", min_length=0)
    requested_items: list[MissingItemRequest] = Field(default_factory=list)
    compliance_summary: str = ""


# --------------------------------------------------------------------------- #
# Request / response contracts
# --------------------------------------------------------------------------- #
class EmailDraftRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    # Core inputs. Only `missing_items` is required (it's what the validator
    # produces); the rest are seed/context with graceful fallbacks so the agent
    # composes cleanly after the validator.
    missing_items: list[MissingItemInput] = Field(...)
    client_name: str | None = Field(default=None, description="Recipient client/entity name.")
    source_doc: str | None = Field(default=None, description="Document the findings relate to.")
    reason: str | None = Field(default=None, description="Validator's blocking reason.")
    missing_item_explanations: dict[str, str] = Field(
        default_factory=dict,
        description="Per-field analyst explanations: field_name -> why it's needed.",
    )
    relationship_manager: str | None = None
    analyst_name: str | None = None
    jurisdiction: str | None = None
    onboarding_type: str | None = None


class EmailDraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = ""
    body: str = ""
    requested_items: list[MissingItemRequest] = Field(default_factory=list)
    compliance_summary: str = ""
    review_required: bool = True


__all__ = [
    "MissingItemInput",
    "EmailSubject",
    "EmailBody",
    "MissingItemRequest",
    "EmailDraft",
    "EmailDraftRequest",
    "EmailDraftResponse",
]
