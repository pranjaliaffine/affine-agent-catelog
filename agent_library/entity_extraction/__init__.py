"""Entity Extraction Agent package.

Importing the package imports the agent class, making it discoverable by the
framework loader (a ``BaseAgent`` subclass registers on import).
"""

from __future__ import annotations

from agent_library.entity_extraction.agent import (
    AGENT_NAME,
    EntityExtractionAgent,
    deterministic_id,
    make_entity_id,
    make_relationship_id,
    make_ubo_id,
)
from agent_library.entity_extraction.config import EntityExtractionConfig
from agent_library.entity_extraction.contract import (
    AgentContract,
    ContractField,
    build_contract,
)
from agent_library.entity_extraction.models import (
    Entity,
    EntityExtractionRequest,
    EntityExtractionResponse,
    OwnershipRelationship,
    UBO,
)

__all__ = [
    "EntityExtractionAgent",
    "AGENT_NAME",
    "EntityExtractionConfig",
    "Entity",
    "OwnershipRelationship",
    "UBO",
    "EntityExtractionResponse",
    "EntityExtractionRequest",
    "AgentContract",
    "ContractField",
    "build_contract",
    "deterministic_id",
    "make_entity_id",
    "make_relationship_id",
    "make_ubo_id",
]
