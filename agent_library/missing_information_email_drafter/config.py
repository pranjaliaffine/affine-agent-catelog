"""Per-agent configuration for the Missing Information Email Drafter.

Overridable via ``AGENT_EMAIL_DRAFTER_`` env vars. Each field maps 1:1 to a
``configuration_parameters`` metadata entry (asserted by a test).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EmailDrafterConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENT_EMAIL_DRAFTER_",
        extra="ignore",
    )

    temperature: float = Field(
        default=0.3, ge=0.0, le=2.0,
        description="Sampling temperature; a little warmth for natural prose.",
    )
    max_output_tokens: int = Field(
        default=2048, gt=0, description="Maximum tokens for the model's JSON response."
    )
    tone: Literal["formal", "friendly_professional"] = Field(
        default="formal", description="Overall tone of the drafted email."
    )
    signoff_name: str = Field(
        default="Compliance Team", description="Name used in the email sign-off."
    )
    always_require_review: bool = Field(
        default=True,
        description="Always flag the draft for analyst review before sending.",
    )

    def llm_kwargs(self) -> dict[str, object]:
        return {"temperature": self.temperature, "max_tokens": self.max_output_tokens}


__all__ = ["EmailDrafterConfig"]
