"""Tests for the KYC Policy Completeness Validator.

Self-contained (inline fixtures). Async tests rely on ``asyncio_mode = "auto"``.
Deterministic rule behaviour is tested directly against ``PolicyEngine`` (no LLM),
while agent-level tests drive the full pipeline with a ``StubLLMClient``.

Covers: happy path, missing fields, required_if, must_be_declared, empty inputs,
malformed extraction output, invalid LLM response, metadata generation, contract
generation, and workflow execution.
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
    ExecutionStatus,
    ExecutionContext,
    Settings,
    WorkflowExecutor,
    WorkflowStatus,
    get_logger,
)
from agent_library.shared.container import ServiceContainer
from agent_library.shared.llm.azure_openai import StubLLMClient

from agent_library.kyc_validator import KYCPolicyCompletenessValidator, PolicyEngine
from agent_library.kyc_validator.agent import AGENT_NAME
from agent_library.kyc_validator.models import (
    KYCPolicy,
    KYCValidationRequest,
    PolicyContext,
    PolicyField,
    PolicyFieldExtraction,
    RequiredIfRule,
)

PACKAGE_DIR = Path(__file__).resolve().parents[1]


def _ext(value: str | None = "x", present: bool = True, conf: float = 0.9):
    return PolicyFieldExtraction(present=present, value=value, source="extraction", confidence=conf)


# --------------------------------------------------------------------------- #
# Deterministic PolicyEngine tests (no LLM)
# --------------------------------------------------------------------------- #
def test_engine_required_missing_blocks():
    pol = KYCPolicy(fields=[PolicyField(name="legal_entity_name", required=True)])
    ev = PolicyEngine(pol).evaluate({})
    assert ev.is_blocking
    assert [m.rule for m in ev.missing_items] == ["required"]


def test_engine_required_if_rule():
    pol = KYCPolicy(fields=[
        PolicyField(name="source_of_wealth",
                    required_if=[RequiredIfRule(when="client_type", equals=["high_net_worth"])]),
    ])
    # Not triggered when client_type differs.
    ev_off = PolicyEngine(pol).evaluate({}, context=PolicyContext(client_type="corporate"))
    assert not ev_off.is_blocking and ev_off.missing_items == []
    # Triggered.
    ev_on = PolicyEngine(pol).evaluate({}, context=PolicyContext(client_type="high_net_worth"))
    assert ev_on.is_blocking
    assert ev_on.missing_items[0].rule == "required_if"


def test_engine_must_be_declared_rule():
    pol = KYCPolicy(fields=[PolicyField(name="source_of_funds", must_be_declared=True)])
    ev = PolicyEngine(pol).evaluate({})
    assert ev.is_blocking
    assert ev.missing_items[0].rule == "must_be_declared"
    # A legitimate "none" declaration counts as present (not a null sentinel).
    pep = KYCPolicy(fields=[PolicyField(name="pep_status", must_be_declared=True,
                                        allowed_values=["none", "domestic_pep"])])
    ev2 = PolicyEngine(pep).evaluate({"pep_status": _ext("none")})
    assert not ev2.is_blocking


def test_engine_allowed_values_and_dependencies():
    pol = KYCPolicy(fields=[
        PolicyField(name="entity_type", required=True, allowed_values=["corporation", "llc"]),
        PolicyField(name="ubo_identification", required=True, field_dependencies=["ubo_full_name"]),
    ])
    ev = PolicyEngine(pol).evaluate({
        "entity_type": _ext("bank"),              # not allowed
        "ubo_identification": _ext("yes"),        # present but dependency missing
    })
    gap_types = {g.gap_type for g in ev.compliance_gaps}
    assert "allowed_values" in gap_types and "field_dependency" in gap_types


def test_engine_min_confidence_treats_low_as_absent():
    pol = KYCPolicy(fields=[PolicyField(name="tax_identification_number", required=True)])
    ev = PolicyEngine(pol).evaluate(
        {"tax_identification_number": _ext("123", conf=0.2)}, min_field_confidence=0.5
    )
    assert ev.is_blocking  # low-confidence mapping treated as missing


# --------------------------------------------------------------------------- #
# Agent fixtures
# --------------------------------------------------------------------------- #
SMALL_POLICY = KYCPolicy(fields=[
    PolicyField(name="legal_entity_name", required=True),
    PolicyField(name="source_of_funds", must_be_declared=True),
    PolicyField(name="entity_type", required=True, allowed_values=["corporation", "llc"]),
]).model_dump(mode="json")


def _context(mapping: dict) -> ExecutionContext:
    stub = StubLLMClient(structured_defaults={"extracted_policy_fields": mapping})
    return ExecutionContext(
        services=ServiceContainer.for_testing(llm=stub),
        settings=Settings(environment="test"),
        logger=get_logger("kyc_validator.test"),
    )


@pytest.fixture
def registry() -> AgentRegistry:
    reg = AgentRegistry()
    reg.register(KYCPolicyCompletenessValidator)
    return reg


async def _run(reg, ctx, mapping_fields=None, **data):
    data.setdefault("entities", [{"entity_name": "Acme Ltd"}])
    data.setdefault("ownership_relationships", [])
    data.setdefault("ubo_registry", [{"full_name": "Jane Doe"}])
    data.setdefault("kyc_policy", SMALL_POLICY)
    agent = reg.create(AGENT_NAME, ctx)
    return await AgentExecutor(logger=ctx.logger).run(agent, AgentInput.of(**data), ctx)


# --------------------------------------------------------------------------- #
# Agent-level tests
# --------------------------------------------------------------------------- #
async def test_happy_path(registry):
    mapping = {
        "legal_entity_name": _ext("Acme Ltd").model_dump(),
        "source_of_funds": _ext("operating revenue").model_dump(),
        "entity_type": _ext("corporation").model_dump(),
    }
    ctx = _context(mapping)
    out = await _run(registry, ctx, entities=[{"entity_name": "Acme Ltd"}])
    assert out.ok and out.status is ExecutionStatus.SUCCESS
    assert out.data["is_blocking"] is False
    assert out.data["missing_items"] == []
    assert set(out.data["extracted_policy_fields"]) == {
        "legal_entity_name", "source_of_funds", "entity_type"
    }


async def test_missing_fields_blocks(registry):
    mapping = {"legal_entity_name": _ext("Acme Ltd").model_dump()}  # others absent
    ctx = _context(mapping)
    out = await _run(registry, ctx)
    assert out.ok
    assert out.data["is_blocking"] is True
    rules = {m["rule"] for m in out.data["missing_items"]}
    assert "must_be_declared" in rules  # source_of_funds missing
    assert out.data["recommendations"]


async def test_empty_inputs_block_with_missing(registry):
    """Empty (but present) arrays validate, then policy flags missing fields."""
    ctx = _context({})  # LLM finds nothing
    out = await _run(registry, ctx, entities=[], ownership_relationships=[], ubo_registry=[])
    assert out.ok
    assert out.data["is_blocking"] is True
    assert len(out.data["missing_items"]) >= 1


async def test_malformed_extraction_output_fails_input(registry):
    """An entity missing the required entity_name -> input-phase failure."""
    ctx = _context({})
    out = await _run(registry, ctx, entities=[{"jurisdiction": "UK"}])  # no entity_name
    assert not out.ok
    assert out.status is ExecutionStatus.FAILED
    assert out.error["details"]["phase"] == "input"


async def test_invalid_llm_response_fails(registry):
    bad = StubLLMClient(structured_defaults={"extracted_policy_fields": "not-an-object"})
    ctx = ExecutionContext(services=ServiceContainer.for_testing(llm=bad),
                           settings=Settings(), logger=get_logger("t"))
    out = await _run(registry, ctx)
    assert not out.ok
    assert out.status is ExecutionStatus.FAILED
    assert out.error["error"] == "AgentException"


async def test_required_if_through_agent(registry):
    """client_type context drives a required_if rule end-to-end."""
    policy = KYCPolicy(fields=[
        PolicyField(name="source_of_wealth",
                    required_if=[RequiredIfRule(when="client_type", equals=["high_net_worth"])]),
    ]).model_dump(mode="json")
    ctx = _context({})
    out = await _run(registry, ctx, kyc_policy=policy, client_type="high_net_worth")
    assert out.data["is_blocking"] is True
    assert out.data["missing_items"][0]["rule"] == "required_if"


async def test_uses_bundled_default_policy_when_absent(registry):
    """No policy supplied -> bundled 28-field default is used."""
    ctx = _context({})
    out = await _run(registry, ctx, kyc_policy=None)
    assert out.ok and out.data["is_blocking"] is True
    assert len(out.data["missing_items"]) >= 20  # most of the default policy missing


# --------------------------------------------------------------------------- #
# Metadata / contract / discovery / workflow
# --------------------------------------------------------------------------- #
def test_spec_json_matches_metadata():
    spec = json.loads((PACKAGE_DIR / "spec.json").read_text())
    assert spec == KYCPolicyCompletenessValidator.metadata.model_dump(mode="json")


def test_metadata_io_matches_models():
    md = KYCPolicyCompletenessValidator.metadata
    assert {f.name for f in md.required_inputs} == set(KYCValidationRequest.model_fields)


def test_configuration_parameters_match_config_model():
    from agent_library.kyc_validator.config import KYCValidatorConfig

    declared = {c.name for c in KYCPolicyCompletenessValidator.metadata.configuration_parameters}
    assert declared == set(KYCValidatorConfig.model_fields)


def test_default_policy_loads_and_has_25_plus_fields():
    data = json.loads((PACKAGE_DIR / "kyc_ingestion_policy.json").read_text())
    policy = KYCPolicy.model_validate(data)
    assert len(policy.fields) >= 25


def test_contract_json_matches_builder():
    disk = json.loads((PACKAGE_DIR / "contract.json").read_text())
    from agent_library.kyc_validator.contract import build_contract

    assert disk == build_contract().model_dump(mode="json")


def test_contract_declares_dependencies_and_wiring():
    from agent_library.kyc_validator.contract import build_contract

    c = build_contract()
    assert c.depends_on == ["entity_extraction"]
    assert {"missing_information_email_drafter", "ubo_analysis_engine", "kyc_risk_scoring_agent"} <= set(c.enables)
    assert c.workflow_position == "validation_gate"
    assert {"kyc.entities", "kyc.ownership_relationships", "kyc.ubo_registry"} <= set(c.consumes)
    assert "kyc.is_blocking" in c.produces


def test_contract_can_follow_entity_extraction():
    """The validator wires directly after the entity extraction agent."""
    from agent_library import IOFieldType
    from agent_library.kyc_validator.contract import AgentContract, ContractField, build_contract

    upstream = AgentContract(
        agent_name="entity_extraction", version="1.0", category="Document & Data",
        kind="llm", entrypoint="x:Y", registry_name="entity_extraction", inputs=[],
        outputs=[
            ContractField(name="entities", type=IOFieldType.ARRAY, semantic_type="kyc.entities"),
            ContractField(name="ownership_relationships", type=IOFieldType.ARRAY,
                          semantic_type="kyc.ownership_relationships"),
            ContractField(name="ubo_registry", type=IOFieldType.ARRAY, semantic_type="kyc.ubo_registry"),
        ],
    )
    validator = build_contract()
    assert validator.can_follow([upstream])
    mapping = validator.input_map_from([upstream])
    assert mapping["entities"] == "entities"


def test_discovery_via_load_package():
    reg = AgentRegistry()
    loaded = AgentLoader(reg).load_package("agent_library.kyc_validator")
    assert AGENT_NAME in loaded and AGENT_NAME in reg


async def test_workflow_execution(registry):
    mapping = {
        "legal_entity_name": _ext("Acme Ltd").model_dump(),
        "source_of_funds": _ext("revenue").model_dump(),
        "entity_type": _ext("corporation").model_dump(),
    }
    ctx = _context(mapping)
    result = await WorkflowExecutor(registry).run(
        [AGENT_NAME],
        AgentInput.of(entities=[{"entity_name": "Acme Ltd"}], ownership_relationships=[],
                      ubo_registry=[{"full_name": "Jane"}], kyc_policy=SMALL_POLICY),
        ctx,
    )
    assert result.ok and result.status is WorkflowStatus.SUCCESS
    assert "is_blocking" in result.state
    assert result.outputs[0].agent == AGENT_NAME
