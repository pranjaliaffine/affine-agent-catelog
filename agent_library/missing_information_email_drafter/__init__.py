"""Missing Information Email Drafter package."""

from __future__ import annotations

from agent_library.missing_information_email_drafter.agent import (
    AGENT_NAME,
    MissingInformationEmailDrafter,
)
from agent_library.missing_information_email_drafter.config import EmailDrafterConfig
from agent_library.missing_information_email_drafter.contract import (
    AgentContract,
    ContractField,
    WorkflowPosition,
    build_contract,
)
from agent_library.missing_information_email_drafter.models import (
    EmailBody,
    EmailDraft,
    EmailDraftRequest,
    EmailDraftResponse,
    EmailSubject,
    MissingItemInput,
    MissingItemRequest,
)

__all__ = [
    "MissingInformationEmailDrafter",
    "AGENT_NAME",
    "EmailDrafterConfig",
    "MissingItemInput",
    "EmailSubject",
    "EmailBody",
    "MissingItemRequest",
    "EmailDraft",
    "EmailDraftRequest",
    "EmailDraftResponse",
    "AgentContract",
    "ContractField",
    "WorkflowPosition",
    "build_contract",
]
