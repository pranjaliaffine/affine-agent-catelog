"""Tests for the Missing Information Email Drafter.

Self-contained; agent-level tests drive the full pipeline with a ``StubLLMClient``.
Async tests rely on ``asyncio_mode = "auto"``.

Covers: happy path, multiple missing items, empty missing items, malformed
validator output, invalid LLM response, metadata generation, contract generation,
workflow execution, and the plain-text (no-HTML) guarantee.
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

from agent_library.missing_information_email_drafter import (
    AGENT_NAME,
    MissingInformationEmailDrafter,
)

PACKAGE_DIR = Path(__file__).resolve().parents[1]


def _draft(subject="Action required: outstanding KYC information",
           body="Dear Acme,\n\nWe need:\n- source of funds\n\nKind regards,\nCompliance Team",
           items=None, summary="1 outstanding item."):
    return {
        "subject": subject,
        "body": body,
        "requested_items": items if items is not None else [
            {"field_name": "source_of_funds", "request_text": "Please provide source of funds.",
             "reason": "Required to verify origin of funds."}
        ],
        "compliance_summary": summary,
    }


def _context(draft: dict | None = None) -> ExecutionContext:
    llm = StubLLMClient(structured_defaults=draft if draft is not None else _draft())
    return ExecutionContext(
        services=ServiceContainer.for_testing(llm=llm),
        settings=Settings(environment="test"),
        logger=get_logger("email_drafter.test"),
    )


@pytest.fixture
def registry() -> AgentRegistry:
    reg = AgentRegistry()
    reg.register(MissingInformationEmailDrafter)
    return reg


async def _run(reg, ctx, **data):
    data.setdefault("client_name", "Acme Holdings Ltd")
    data.setdefault("missing_items", [{"field_name": "source_of_funds", "rule": "must_be_declared"}])
    agent = reg.create(AGENT_NAME, ctx)
    return await AgentExecutor(logger=ctx.logger).run(agent, AgentInput.of(**data), ctx)


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
async def test_happy_path(registry):
    out = await _run(registry, _context())
    assert out.ok and out.status is ExecutionStatus.SUCCESS
    assert out.data["subject"]
    assert out.data["body"]
    assert out.data["review_required"] is True
    assert len(out.data["requested_items"]) == 1


async def test_multiple_missing_items(registry):
    items = [
        {"field_name": "source_of_funds", "request_text": "Please provide source of funds.", "reason": "r1"},
        {"field_name": "ubo_verification_document", "request_text": "Please provide UBO ID.", "reason": "r2"},
        {"field_name": "pep_status", "request_text": "Please declare PEP status.", "reason": "r3"},
    ]
    ctx = _context(_draft(items=items, summary="3 outstanding items."))
    out = await _run(
        registry, ctx,
        missing_items=[
            {"field_name": "source_of_funds"},
            {"field_name": "ubo_verification_document"},
            {"field_name": "pep_status"},
        ],
        missing_item_explanations={"source_of_funds": "needed to verify origin"},
    )
    assert out.ok
    assert len(out.data["requested_items"]) == 3
    assert "3 outstanding" in out.data["compliance_summary"]


async def test_empty_missing_items_no_llm(registry):
    """No outstanding items -> deterministic 'all received' note, no LLM needed."""
    ctx = ExecutionContext(
        services=ServiceContainer.for_testing(),  # default stub returns {} -> would fail schema
        settings=Settings(), logger=get_logger("t"),
    )
    out = await _run(registry, ctx, missing_items=[])
    assert out.ok and out.status is ExecutionStatus.SUCCESS
    assert out.data["requested_items"] == []
    assert "received" in out.data["subject"].lower()
    assert out.data["review_required"] is True


async def test_malformed_validator_output_fails_input(registry):
    """A missing item without field_name -> input-phase failure."""
    ctx = _context()
    out = await _run(registry, ctx, missing_items=[{"description": "no field name here"}])
    assert not out.ok
    assert out.status is ExecutionStatus.FAILED
    assert out.error["details"]["phase"] == "input"


async def test_invalid_llm_response_fails(registry):
    bad = StubLLMClient(structured_defaults={"requested_items": "not-a-list"})
    ctx = ExecutionContext(services=ServiceContainer.for_testing(llm=bad),
                           settings=Settings(), logger=get_logger("t"))
    out = await _run(registry, ctx)
    assert not out.ok
    assert out.error["error"] == "AgentException"


async def test_no_html_in_output(registry):
    """HTML from the model is stripped — body/subject stay plain text."""
    ctx = _context(_draft(subject="Hi <b>Acme</b>", body="<p>Dear Acme</p>\n- provide docs", items=[]))
    out = await _run(registry, ctx)
    assert "<" not in out.data["subject"] and ">" not in out.data["subject"]
    assert "<" not in out.data["body"] and ">" not in out.data["body"]


async def test_fallback_body_when_llm_omits_body(registry):
    ctx = _context(_draft(body="", items=[]))
    out = await _run(registry, ctx, missing_items=[{"field_name": "tax_identification_number"}])
    assert out.ok
    assert "tax identification number" in out.data["body"].lower()
    # requested_items synthesized when LLM returns none.
    assert out.data["requested_items"]


# --------------------------------------------------------------------------- #
# Metadata / contract / discovery / workflow
# --------------------------------------------------------------------------- #
def test_spec_json_matches_metadata():
    spec = json.loads((PACKAGE_DIR / "spec.json").read_text())
    assert spec == MissingInformationEmailDrafter.metadata.model_dump(mode="json")


def test_metadata_io_matches_models():
    from agent_library.missing_information_email_drafter.models import (
        EmailDraftRequest,
        EmailDraftResponse,
    )

    md = MissingInformationEmailDrafter.metadata
    assert {f.name for f in md.required_inputs} == set(EmailDraftRequest.model_fields)
    assert {f.name for f in md.produced_outputs} == set(EmailDraftResponse.model_fields)


def test_configuration_parameters_match_config_model():
    from agent_library.missing_information_email_drafter.config import EmailDrafterConfig

    declared = {c.name for c in MissingInformationEmailDrafter.metadata.configuration_parameters}
    assert declared == set(EmailDrafterConfig.model_fields)


def test_contract_json_matches_builder():
    disk = json.loads((PACKAGE_DIR / "contract.json").read_text())
    from agent_library.missing_information_email_drafter.contract import build_contract

    assert disk == build_contract().model_dump(mode="json")


def test_contract_dependency_and_position():
    from agent_library.missing_information_email_drafter.contract import build_contract

    c = build_contract()
    assert c.depends_on == ["kyc_validator"]
    assert c.workflow_position.can_end is True
    assert c.workflow_position.can_start is False
    assert c.workflow_position.preferred_stage == "client_communication"
    assert {"kyc.missing_items"} <= set(c.consumes)
    assert {"email.subject", "email.body", "email.requested_items"} <= set(c.produces)


def test_contract_can_follow_kyc_validator():
    from agent_library.kyc_validator.contract import build_contract as validator
    from agent_library.missing_information_email_drafter.contract import build_contract as drafter

    d = drafter()
    assert d.can_follow([validator()])
    mapping = d.input_map_from([validator()])
    assert mapping["missing_items"] == "missing_items"
    assert mapping["reason"] == "reason"


def test_discovery_via_load_package():
    reg = AgentRegistry()
    loaded = AgentLoader(reg).load_package("agent_library.missing_information_email_drafter")
    assert AGENT_NAME in loaded and AGENT_NAME in reg


async def test_workflow_execution(registry):
    ctx = _context()
    result = await WorkflowExecutor(registry).run(
        [AGENT_NAME],
        AgentInput.of(client_name="Acme", missing_items=[{"field_name": "source_of_funds"}],
                      reason="Onboarding blocked"),
        ctx,
    )
    assert result.ok and result.status is WorkflowStatus.SUCCESS
    assert "subject" in result.state and "body" in result.state
    assert result.outputs[0].agent == AGENT_NAME
