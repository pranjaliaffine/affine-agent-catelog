"""Per-agent configuration for the KYC Policy Completeness Validator.

Overridable via ``AGENT_KYC_VALIDATOR_`` environment variables. Each field maps
1:1 to a ``configuration_parameters`` metadata entry (asserted by a test).
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class KYCValidatorConfig(BaseSettings):
    """Runtime configuration for :class:`KYCPolicyCompletenessValidator`."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_KYC_VALIDATOR_",
        extra="ignore",
    )

    temperature: float = Field(
        default=0.0, ge=0.0, le=2.0,
        description="Sampling temperature; 0 for deterministic field mapping.",
    )
    max_output_tokens: int = Field(
        default=4096, gt=0, description="Maximum tokens for the model's JSON response."
    )
    policy_path: str | None = Field(
        default=None,
        description="Path to a KYC policy JSON; falls back to the bundled default.",
    )
    block_on_warning: bool = Field(
        default=False,
        description="If True, warning-severity findings also block onboarding.",
    )
    min_field_confidence: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Field mappings below this confidence are treated as absent.",
    )

    def llm_kwargs(self) -> dict[str, object]:
        return {"temperature": self.temperature, "max_tokens": self.max_output_tokens}


__all__ = ["KYCValidatorConfig"]
