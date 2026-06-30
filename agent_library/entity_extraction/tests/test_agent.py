"""Tests for the Entity Extraction Agent.

Self-contained (inline fixtures, no external conftest) so the package is
copy-portable. Async tests rely on the repo's ``asyncio_mode = "auto"``.

Covers: happy path, malformed document, empty document, invalid LLM response,
deterministic ID generation, metadata generation, contract generation, registry
registration, dynamic discovery, and workflow execution.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_library import (
    AgentExecutor,
    AgentInput,
    AgentLoader,
    AgentRegistry,
    ExecutionContext,
    ExecutionStatus,
    Settings,
    WorkflowExecutor,
    WorkflowStatus,
    get_logger,
)
from agent_library.shared.container import ServiceContainer
from agent_library.shared.llm.azure_openai import StubLLMClient

from agent_library.entity_extraction import EntityExtractionAgent
from agent_library.entity_extraction.agent import (
    AGENT_NAME,
    make_entity_id,
    make_relationship_id,
    make_ubo_id,
)

PACKAGE_DIR = Path(__file__).resolve().parents[1]

VALID_RESPONSE: dict = {
    "entities": [
        {"entity_name": "Acme Holdings Ltd", "entity_type": "corporation",
         "jurisdiction": "Cayman Islands", "incorporation_date": "2014-03-09",
         "registered_address": "PO Box 1, George Town", "confidence": 0.95},
        {"entity_name": "Acme Sub LLC", "entity_type": "llc",
         "jurisdiction": "Delaware", "confidence": 0.9},
    ],
    "ownership_relationships": [
        {"parent_entity_name": "Acme Holdings Ltd", "child_entity_name": "Acme Sub LLC",
         "ownership_percentage": 100, "control_type": "direct", "confidence": 0.92},
    ],
    "ubo_registry": [
        {"full_name": "Jane Doe", "nationality": "British", "ownership_percentage": 60,
         "passport_number": "X1234567", "linked_entities": ["Acme Holdings Ltd"],
         "confidence": 0.88},
    ],
    "extraction_confidence": 0.9,
}


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _context(llm: StubLLMClient) -> ExecutionContext:
    return ExecutionContext(
        services=ServiceContainer.for_testing(llm=llm),
        settings=Settings(environment="test"),
        logger=get_logger("entity_extraction.test"),
    )


@pytest.fixture
def context() -> ExecutionContext:
    return _context(StubLLMClient(structured_defaults=VALID_RESPONSE))


@pytest.fixture
def registry() -> AgentRegistry:
    reg = AgentRegistry()
    reg.register(EntityExtractionAgent)
    return reg


async def _run(reg: AgentRegistry, ctx: ExecutionContext, **data):
    agent = reg.create(AGENT_NAME, ctx)
    return await AgentExecutor(logger=ctx.logger).run(agent, AgentInput.of(**data), ctx)


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
async def test_happy_path(registry, context):
    out = await _run(registry, context, document_text="Acme corporate structure...",
                     filename="acme.pdf", source_document_id="DOC-1")
    assert out.ok
    assert out.status is ExecutionStatus.SUCCESS
    assert len(out.data["entities"]) == 2
    assert len(out.data["ownership_relationships"]) == 1
    assert len(out.data["ubo_registry"]) == 1
    # IDs are populated and relationship endpoints resolve to entity IDs.
    ent_ids = {e["entity_id"] for e in out.data["entities"]}
    rel = out.data["ownership_relationships"][0]
    assert rel["relationship_id"].startswith("REL_")
    assert rel["parent_entity_id"] in ent_ids and rel["child_entity_id"] in ent_ids
    ubo = out.data["ubo_registry"][0]
    assert ubo["ubo_id"].startswith("UBO_")
    assert ubo["linked_entity_ids"] and ubo["linked_entity_ids"][0] in ent_ids


async def test_malformed_document_missing_field(registry, context):
    """Missing the required document_text key -> input-phase failure."""
    out = await _run(registry, context, filename="acme.pdf")
    assert not out.ok
    assert out.status is ExecutionStatus.FAILED
    assert out.error["details"]["phase"] == "input"


async def test_empty_document(registry, context):
    """Whitespace-only text fails min_length -> input-phase failure."""
    out = await _run(registry, context, document_text="   ")
    assert not out.ok
    assert out.error["details"]["phase"] == "input"


async def test_invalid_llm_response():
    """LLM output that doesn't match the schema -> a clean agent failure."""
    bad = StubLLMClient(structured_defaults={"entities": "not-a-list"})
    ctx = _context(bad)
    reg = AgentRegistry()
    reg.register(EntityExtractionAgent)
    out = await _run(reg, ctx, document_text="some text")
    assert not out.ok
    assert out.status is ExecutionStatus.FAILED
    assert out.error["error"] == "AgentException"


async def test_confidence_filtering_is_graph_consistent():
    """Dropping a low-confidence entity also drops edges/links referencing it."""
    resp = {
        "entities": [
            {"entity_name": "Strong Co", "confidence": 0.9},
            {"entity_name": "Weak Co", "confidence": 0.2},
        ],
        "ownership_relationships": [
            {"parent_entity_name": "Strong Co", "child_entity_name": "Weak Co",
             "ownership_percentage": 100, "confidence": 0.95},
        ],
        "ubo_registry": [
            {"full_name": "Owner One", "linked_entities": ["Strong Co", "Weak Co"],
             "confidence": 0.9},
        ],
        "extraction_confidence": 0.8,
    }
    ctx = _context(StubLLMClient(structured_defaults=resp))
    ctx.extra[AGENT_NAME] = {"include_low_confidence": False, "min_confidence": 0.5}
    reg = AgentRegistry(); reg.register(EntityExtractionAgent)
    out = await _run(reg, ctx, document_text="doc")
    assert out.ok
    names = {e["entity_name"] for e in out.data["entities"]}
    assert names == {"Strong Co"}                       # Weak Co dropped
    assert out.data["ownership_relationships"] == []    # edge to Weak Co removed
    ubo = out.data["ubo_registry"][0]
    assert len(ubo["linked_entity_ids"]) == 1           # Weak Co link pruned


async def test_empty_extraction_is_success(registry, context):
    """A document with no findings returns empty arrays, not an error."""
    empty = StubLLMClient(structured_defaults={
        "entities": [], "ownership_relationships": [], "ubo_registry": [],
        "extraction_confidence": 0.1,
    })
    ctx = _context(empty)
    reg = AgentRegistry()
    reg.register(EntityExtractionAgent)
    out = await _run(reg, ctx, document_text="nothing relevant here")
    assert out.ok
    assert out.data["entities"] == []


# --------------------------------------------------------------------------- #
# Deterministic ID generation
# --------------------------------------------------------------------------- #
def test_id_generation_is_deterministic_and_prefixed():
    a = make_entity_id("Acme Holdings Ltd", "Cayman Islands")
    b = make_entity_id("  acme   holdings  ltd ", "cayman islands")  # normalised match
    c = make_entity_id("Different Co")
    assert a.startswith("ENT_") and a == b and a != c
    assert make_relationship_id("ENT_x", "ENT_y", "direct").startswith("REL_")
    assert make_ubo_id("Jane Doe", "X1234567").startswith("UBO_")


def test_id_hash_length_is_configurable():
    short = make_entity_id("Acme", length=8)
    assert len(short.split("_", 1)[1]) == 8


async def test_run_produces_stable_ids(registry, context):
    """Same input + same extraction ⇒ identical IDs across runs (idempotent)."""
    out1 = await _run(registry, context, document_text="doc")
    ctx2 = _context(StubLLMClient(structured_defaults=VALID_RESPONSE))
    reg2 = AgentRegistry(); reg2.register(EntityExtractionAgent)
    out2 = await _run(reg2, ctx2, document_text="doc")
    assert [e["entity_id"] for e in out1.data["entities"]] == \
           [e["entity_id"] for e in out2.data["entities"]]


# --------------------------------------------------------------------------- #
# Metadata generation
# --------------------------------------------------------------------------- #
def test_spec_json_matches_metadata():
    spec = json.loads((PACKAGE_DIR / "spec.json").read_text())
    assert spec == EntityExtractionAgent.metadata.model_dump(mode="json")


def test_metadata_io_matches_models():
    from agent_library.entity_extraction.models import (
        EntityExtractionRequest,
        EntityExtractionResponse,
    )

    md = EntityExtractionAgent.metadata
    assert {f.name for f in md.required_inputs} == set(EntityExtractionRequest.model_fields)
    assert {f.name for f in md.produced_outputs} == set(EntityExtractionResponse.model_fields)


def test_configuration_parameters_match_config_model():
    from agent_library.entity_extraction.config import EntityExtractionConfig

    declared = {c.name for c in EntityExtractionAgent.metadata.configuration_parameters}
    assert declared == set(EntityExtractionConfig.model_fields)


# --------------------------------------------------------------------------- #
# Contract generation / composition
# --------------------------------------------------------------------------- #
def test_contract_json_matches_builder():
    disk = json.loads((PACKAGE_DIR / "contract.json").read_text())
    from agent_library.entity_extraction.contract import build_contract

    assert disk == build_contract().model_dump(mode="json")


def test_contract_exposes_wiring_and_codegen_metadata():
    from agent_library.entity_extraction.contract import build_contract

    c = build_contract()
    assert c.entrypoint == "agent_library.entity_extraction.agent:EntityExtractionAgent"
    assert c.registry_name == AGENT_NAME
    assert c.kind.value == "llm"
    assert "document.text" in c.consumed_semantic_types()
    assert {"kyc.entities", "kyc.ownership_relationships", "kyc.ubo_registry"} <= \
        c.produced_semantic_types()
    assert c.default_retry.max_attempts >= 1


def test_contract_can_be_fed_by_an_ingestion_agent():
    """Composer can wire an upstream producer of document.text into this agent."""
    from agent_library import IOFieldType
    from agent_library.entity_extraction.contract import (
        AgentContract,
        ContractField,
        build_contract,
    )

    ingestion = AgentContract(
        agent_name="document_ingestion_agent", version="1.0", category="Document & Data",
        kind="rule_based", entrypoint="x:Y", registry_name="document_ingestion_agent",
        inputs=[],
        outputs=[ContractField(name="text", type=IOFieldType.STRING,
                               semantic_type="document.text", required=True)],
    )
    extractor = build_contract()
    assert extractor.can_follow([ingestion])
    assert extractor.input_map_from([ingestion]) == {"document_text": "text"}


# --------------------------------------------------------------------------- #
# Registry / discovery / workflow
# --------------------------------------------------------------------------- #
def test_registry_registration(registry):
    assert AGENT_NAME in registry
    assert registry.get(AGENT_NAME) is EntityExtractionAgent
    assert EntityExtractionAgent in registry.find_by_capability("ubo_identification")


def test_discovery_via_load_package():
    reg = AgentRegistry()
    loaded = AgentLoader(reg).load_package("agent_library.entity_extraction")
    assert AGENT_NAME in loaded and AGENT_NAME in reg


async def test_workflow_execution(registry, context):
    result = await WorkflowExecutor(registry).run(
        [AGENT_NAME],
        AgentInput.of(document_text="Acme...", source_document_id="DOC-1"),
        context,
    )
    assert result.ok
    assert result.status is WorkflowStatus.SUCCESS
    assert "entities" in result.state
    assert result.outputs[0].agent == AGENT_NAME
