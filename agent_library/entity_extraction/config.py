"""Per-agent configuration for the Entity Extraction Agent.

Overridable via environment variables with the ``AGENT_ENTITY_EXTRACTION_``
prefix, e.g.::

    AGENT_ENTITY_EXTRACTION_TEMPERATURE=0
    AGENT_ENTITY_EXTRACTION_ID_HASH_LENGTH=20

Each field maps 1:1 to a ``configuration_parameters`` entry in the agent's
metadata (asserted by a test). The Azure deployment/endpoint themselves come from
the framework's global ``Settings.azure_openai`` — only extraction-specific knobs
live here.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EntityExtractionConfig(BaseSettings):
    """Runtime configuration for :class:`EntityExtractionAgent`."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_ENTITY_EXTRACTION_",
        extra="ignore",
    )

    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature; 0 for deterministic extraction.",
    )
    max_output_tokens: int = Field(
        default=4096,
        gt=0,
        description="Maximum tokens for the model's JSON response.",
    )
    id_hash_length: int = Field(
        default=16,
        ge=8,
        le=40,
        description="Hex length of generated SHA1 IDs.",
    )
    min_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Drop records below this confidence when filtering is on.",
    )
    include_low_confidence: bool = Field(
        default=True,
        description="If False, records below min_confidence are discarded.",
    )

    def llm_kwargs(self) -> dict[str, object]:
        """Provider kwargs forwarded to the LLM client for this call."""
        return {
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }


__all__ = ["EntityExtractionConfig"]
