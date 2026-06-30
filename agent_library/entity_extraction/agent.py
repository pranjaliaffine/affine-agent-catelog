"""Entity Extraction Agent — first production agent.

Extracts entities, ownership relationships, and UBO records from KYC document
text into structured JSON for SQL persistence and graph analysis. Built strictly
on the golden Template Agent pattern: typed contracts, model-derived metadata,
the four lifecycle hooks, discovery-friendly (no import-time registration), and
LLM access via the injected client (never a provider SDK directly).

Origin: JPMC KYC Risk Pre-Screening (UBO GraphRAG).
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_library import (
    AgentInput,
    AgentKind,
    AgentMetadata,
    AgentException,
    Capability,
    ClarificationQuestion,
    ConfigurationParameter,
    ExecutionContext,
    Integration,
    IOFieldType,
    LLMAgent,
    TriggerCondition,
    ValidationException,
    WorkflowPattern,
)

from agent_library.entity_extraction.config import EntityExtractionConfig
from agent_library.entity_extraction.models import (
    Entity,
    EntityExtractionRequest,
    EntityExtractionResponse,
    OwnershipRelationship,
    UBO,
)
from agent_library.entity_extraction.schemas import PRODUCED_OUTPUTS, REQUIRED_INPUTS

AGENT_NAME = "entity_extraction"
DEFAULT_ID_HASH_LENGTH = 16

_PROMPT_PATH = Path(__file__).with_name("prompt.txt")


@lru_cache(maxsize=1)
def _system_prompt() -> str:
    """Load and cache the external extraction prompt."""
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()


# --------------------------------------------------------------------------- #
# Deterministic ID generation (SHA1) — pure, importable, unit-tested
# --------------------------------------------------------------------------- #
def _normalize(value: str | None) -> str:
    """Lowercase, trim, and collapse internal whitespace for stable hashing."""
    return re.sub(r"\s+", " ", (value or "").strip()).lower()


def deterministic_id(prefix: str, *parts: str | None, length: int = DEFAULT_ID_HASH_LENGTH) -> str:
    """``PREFIX_<sha1(normalized parts)>`` — stable across runs and processes."""
    digest = hashlib.sha1("|".join(_normalize(p) for p in parts).encode("utf-8"))
    return f"{prefix}_{digest.hexdigest()[:length]}"


def make_entity_id(name: str, jurisdiction: str | None = None, *, length: int = DEFAULT_ID_HASH_LENGTH) -> str:
    return deterministic_id("ENT", name, jurisdiction, length=length)


def make_relationship_id(
    parent_id: str, child_id: str, control_type: str | None = None, *, length: int = DEFAULT_ID_HASH_LENGTH
) -> str:
    return deterministic_id("REL", parent_id, child_id, control_type, length=length)


def make_ubo_id(full_name: str, passport_number: str | None = None, *, length: int = DEFAULT_ID_HASH_LENGTH) -> str:
    # Passport is the strongest natural key; fall back to name alone if absent.
    return deterministic_id("UBO", full_name, passport_number, length=length)


class EntityExtractionAgent(LLMAgent[EntityExtractionRequest]):
    """Extracts entities, ownership graph, and UBOs from KYC document text."""

    metadata = AgentMetadata(
        agent_name=AGENT_NAME,
        version="1.0",
        category="Document & Data",
        description=(
            "Extracts entities, ownership relationships, and UBO registry records "
            "from corporate KYC document text into structured JSON for SQL "
            "persistence. Generates deterministic SHA1 IDs when source IDs are "
            "absent. Origin: JPMC KYC Risk Pre-Screening (UBO GraphRAG)."
        ),
        kind=AgentKind.LLM,
        capabilities=[
            Capability(name="entity_extraction", description="Identify legal entities and persons."),
            Capability(name="ownership_graph_extraction", description="Extract ownership/control edges."),
            Capability(name="ubo_identification", description="Identify ultimate beneficial owners."),
            Capability(name="document_understanding", description="Interpret unstructured KYC text."),
        ],
        keywords=[
            "kyc", "ubo", "entity-extraction", "ownership", "aml", "compliance",
            "graphrag", "due-diligence", "corporate-registry", "beneficial-owner",
        ],
        business_use_cases=[
            "KYC risk pre-screening for corporate onboarding.",
            "Ultimate Beneficial Owner discovery and registry population.",
            "AML investigations requiring corporate ownership graphs.",
            "Building a UBO GraphRAG knowledge base from filings.",
        ],
        required_inputs=REQUIRED_INPUTS,
        produced_outputs=PRODUCED_OUTPUTS,
        trigger_conditions=[
            TriggerCondition(
                description="A KYC document needs structured entity/UBO extraction.",
                when_keywords=["kyc", "ubo", "ownership", "incorporation", "beneficial owner"],
                when_inputs_present=["document_text"],
            ),
        ],
        compatible_agents=["document_ingestion_agent"],
        enables_agents=["ubo_graph_builder", "sanctions_screening_agent", "kyc_risk_scoring_agent"],
        workflow_patterns=[
            WorkflowPattern(
                name="kyc_prescreening",
                description="Ingest a document, extract the ownership graph, then score risk.",
                sequence=[
                    "document_ingestion_agent",
                    AGENT_NAME,
                    "ubo_graph_builder",
                    "kyc_risk_scoring_agent",
                ],
            ),
            WorkflowPattern(
                name="standalone_extraction",
                description="Extract structured KYC data from already-extracted text.",
                sequence=[AGENT_NAME],
            ),
        ],
        clarification_questions=[
            ClarificationQuestion(
                id="include_low_confidence",
                question="Include low-confidence extractions in the output?",
                type="boolean",
                required=False,
                maps_to="include_low_confidence",
            ),
            ClarificationQuestion(
                id="min_confidence",
                question="Minimum confidence threshold for retained records (0–1)?",
                type="number",
                required=False,
                maps_to="min_confidence",
            ),
        ],
        configuration_parameters=[
            ConfigurationParameter(
                name="temperature", type=IOFieldType.NUMBER, default=0.0,
                description="Sampling temperature; 0 for deterministic extraction.",
            ),
            ConfigurationParameter(
                name="max_output_tokens", type=IOFieldType.INTEGER, default=4096,
                description="Maximum tokens for the model's JSON response.",
            ),
            ConfigurationParameter(
                name="id_hash_length", type=IOFieldType.INTEGER, default=16,
                description="Hex length of generated SHA1 IDs.",
            ),
            ConfigurationParameter(
                name="min_confidence", type=IOFieldType.NUMBER, default=0.0,
                description="Drop records below this confidence when filtering is on.",
            ),
            ConfigurationParameter(
                name="include_low_confidence", type=IOFieldType.BOOLEAN, default=True,
                description="If False, records below min_confidence are discarded.",
            ),
        ],
        tech_stack=["python-3.12", "pydantic-v2", "azure-openai", "pymupdf", "python-docx"],
        integrations=[
            Integration(name="azure_openai", description="LLM structured extraction.", required=True),
            Integration(name="azure_blob", description="Source document storage.", required=False),
            Integration(name="azure_sql", description="Persistence of extracted records.", required=False),
        ],
    )

    # ----- lifecycle hooks ------------------------------------------------- #

    async def validate_input(self, agent_input: AgentInput) -> EntityExtractionRequest:
        try:
            return EntityExtractionRequest.model_validate(agent_input.data)
        except ValidationError as exc:
            raise ValidationException(
                f"Invalid input for '{AGENT_NAME}': {exc.errors(include_url=False)}",
                phase="input",
                agent=AGENT_NAME,
            ) from exc

    async def execute(
        self, payload: EntityExtractionRequest, context: ExecutionContext
    ) -> dict[str, Any]:
        config = self._resolve_config(context)
        user_prompt = self._build_user_prompt(payload)

        try:
            extracted = await self.structured(
                context,
                system=_system_prompt(),
                prompt=user_prompt,
                schema=EntityExtractionResponse,
                **config.llm_kwargs(),
            )
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            # Malformed / non-conforming model output -> a clean agent failure.
            raise AgentException(
                f"LLM returned an invalid extraction response for '{AGENT_NAME}': {exc}",
                agent=AGENT_NAME,
            ) from exc

        enriched = self._post_process(extracted, payload, config)

        context.logger.info(
            "entity_extraction.extracted",
            extra={
                "event": "entity_extraction.extracted",
                "agent": AGENT_NAME,
                "correlation_id": context.correlation_id,
                "source_document_id": payload.source_document_id,
                "entities": len(enriched.entities),
                "relationships": len(enriched.ownership_relationships),
                "ubos": len(enriched.ubo_registry),
            },
        )
        return enriched.model_dump()

    async def validate_output(self, result: Any) -> dict[str, Any]:
        return EntityExtractionResponse.model_validate(result).model_dump()

    # ----- internals ------------------------------------------------------- #

    @staticmethod
    def _resolve_config(context: ExecutionContext) -> EntityExtractionConfig:
        overrides = context.extra.get(AGENT_NAME, {})
        return EntityExtractionConfig(**overrides)

    @staticmethod
    def _build_user_prompt(payload: EntityExtractionRequest) -> str:
        header = []
        if payload.filename:
            header.append(f"Filename: {payload.filename}")
        if payload.source_document_id:
            header.append(f"source_document_id: {payload.source_document_id}")
        prefix = ("\n".join(header) + "\n\n") if header else ""
        return f"{prefix}DOCUMENT TEXT:\n{payload.document_text}"

    def _post_process(
        self,
        extracted: EntityExtractionResponse,
        payload: EntityExtractionRequest,
        config: EntityExtractionConfig,
    ) -> EntityExtractionResponse:
        """Assign deterministic IDs and resolve name-based links to IDs."""
        n = config.id_hash_length

        # 1) Entities: assign IDs and build a name -> id map.
        name_to_id: dict[str, str] = {}
        entities: list[Entity] = []
        for ent in extracted.entities:
            eid = ent.entity_id or make_entity_id(ent.entity_name, ent.jurisdiction, length=n)
            name_to_id[_normalize(ent.entity_name)] = eid
            entities.append(ent.model_copy(update={"entity_id": eid}))

        def resolve_entity(name: str) -> str:
            key = _normalize(name)
            if key not in name_to_id:
                # Referenced but not listed: still produce a stable id for the graph.
                name_to_id[key] = make_entity_id(name, length=n)
            return name_to_id[key]

        # 2) Relationships: resolve endpoints to IDs, then compute relationship_id.
        relationships: list[OwnershipRelationship] = []
        for rel in extracted.ownership_relationships:
            parent_id = rel.parent_entity_id or resolve_entity(rel.parent_entity_name)
            child_id = rel.child_entity_id or resolve_entity(rel.child_entity_name)
            rid = rel.relationship_id or make_relationship_id(
                parent_id, child_id, rel.control_type, length=n
            )
            relationships.append(
                rel.model_copy(
                    update={
                        "relationship_id": rid,
                        "parent_entity_id": parent_id,
                        "child_entity_id": child_id,
                    }
                )
            )

        # 3) UBOs: assign IDs and resolve linked entity names to IDs.
        ubos: list[UBO] = []
        for ubo in extracted.ubo_registry:
            uid = ubo.ubo_id or make_ubo_id(ubo.full_name, ubo.passport_number, length=n)
            linked_ids = [resolve_entity(name) for name in ubo.linked_entities]
            ubos.append(ubo.model_copy(update={"ubo_id": uid, "linked_entity_ids": linked_ids}))

        # 4) Optional confidence filtering — kept graph-consistent: dropping a
        #    low-confidence entity also removes edges/links that reference it, so
        #    the downstream graph never contains orphan endpoints.
        if not config.include_low_confidence:
            thr = config.min_confidence
            dropped_ids = {e.entity_id for e in entities if e.confidence < thr}
            entities = [e for e in entities if e.confidence >= thr]
            relationships = [
                r
                for r in relationships
                if r.confidence >= thr
                and r.parent_entity_id not in dropped_ids
                and r.child_entity_id not in dropped_ids
            ]
            kept_ubos: list[UBO] = []
            for u in ubos:
                if u.confidence < thr:
                    continue
                if dropped_ids:
                    u = u.model_copy(
                        update={
                            "linked_entity_ids": [
                                i for i in u.linked_entity_ids if i not in dropped_ids
                            ]
                        }
                    )
                kept_ubos.append(u)
            ubos = kept_ubos

        return EntityExtractionResponse(
            entities=entities,
            ownership_relationships=relationships,
            ubo_registry=ubos,
            extraction_confidence=extracted.extraction_confidence,
        )


__all__ = [
    "EntityExtractionAgent",
    "AGENT_NAME",
    "deterministic_id",
    "make_entity_id",
    "make_relationship_id",
    "make_ubo_id",
]
