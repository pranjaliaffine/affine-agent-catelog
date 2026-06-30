"""KYC Policy Completeness Validator — production agent.

Validates extracted KYC data against a configurable ingestion policy and decides
whether onboarding/risk-analysis should be blocked because mandatory pre-KYC
information is missing.

Division of responsibility (important):
* The **LLM** only maps evidence from the upstream extraction + source text to
  the policy's fields (``PolicyFieldExtraction`` per field).
* The **deterministic PolicyEngine** makes every pass/fail/block decision.

Built on the canonical Template/Entity-Extraction pattern: typed contracts,
model-derived metadata, the four lifecycle hooks, discovery-friendly, LLM via the
injected client.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_library import (
    AgentException,
    AgentInput,
    AgentKind,
    AgentMetadata,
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

from agent_library.kyc_validator.config import KYCValidatorConfig
from agent_library.kyc_validator.models import (
    KYCPolicy,
    KYCValidationRequest,
    KYCValidationResponse,
    PolicyContext,
    PolicyFieldMapping,
)
from agent_library.kyc_validator.policy_engine import PolicyEngine
from agent_library.kyc_validator.schemas import PRODUCED_OUTPUTS, REQUIRED_INPUTS

AGENT_NAME = "kyc_validator"
_DEFAULT_POLICY_PATH = Path(__file__).with_name("kyc_ingestion_policy.json")
_PROMPT_PATH = Path(__file__).with_name("prompt.txt")


@lru_cache(maxsize=1)
def _system_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()


@lru_cache(maxsize=4)
def _load_policy_file(path: str) -> KYCPolicy:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return KYCPolicy.model_validate(data)


class KYCPolicyCompletenessValidator(LLMAgent[KYCValidationRequest]):
    """Validates extracted KYC data against an ingestion policy."""

    metadata = AgentMetadata(
        agent_name=AGENT_NAME,
        version="2026-03",
        category="Quality & Compliance",
        description=(
            "Validates extracted KYC data (entities, ownership, UBOs) against a "
            "configurable KYC ingestion policy and blocks downstream risk analysis "
            "when mandatory pre-KYC information is missing. The LLM maps evidence "
            "to policy fields; a deterministic engine enforces required, "
            "required_if, must_be_declared, allowed_values, and field-dependency "
            "rules."
        ),
        kind=AgentKind.LLM,
        capabilities=[
            Capability(name="policy_validation", description="Enforce KYC policy rules deterministically."),
            Capability(name="completeness_checking", description="Detect missing mandatory KYC fields."),
            Capability(name="compliance_gap_detection", description="Detect rule/allowed-value violations."),
            Capability(name="onboarding_gating", description="Decide whether onboarding should be blocked."),
        ],
        keywords=[
            "kyc", "compliance", "policy", "validation", "completeness", "aml",
            "onboarding", "gating", "ubo", "required-fields", "due-diligence",
        ],
        business_use_cases=[
            "Gate KYC onboarding until mandatory information is complete.",
            "Pre-screen extracted KYC data before risk scoring.",
            "Generate a checklist of missing items to request from the client.",
            "Enforce jurisdiction/onboarding-specific KYC policy rules.",
        ],
        required_inputs=REQUIRED_INPUTS,
        produced_outputs=PRODUCED_OUTPUTS,
        trigger_conditions=[
            TriggerCondition(
                description="Extracted KYC data must be validated for completeness before risk analysis.",
                when_keywords=["kyc", "completeness", "policy", "onboarding"],
                when_inputs_present=["entities", "ubo_registry"],
            ),
        ],
        compatible_agents=["entity_extraction", "missing_information_email_drafter", "ubo_analysis_engine"],
        enables_agents=[
            "missing_information_email_drafter",
            "ubo_analysis_engine",
            "kyc_risk_scoring_agent",
        ],
        workflow_patterns=[
            WorkflowPattern(
                name="kyc_completeness_gate_to_email",
                description="Extract, validate completeness, then draft a request for missing info.",
                sequence=["entity_extraction", AGENT_NAME, "missing_information_email_drafter"],
            ),
            WorkflowPattern(
                name="kyc_prescreening_to_risk",
                description="Extract, validate, build UBO graph, then score risk.",
                sequence=["entity_extraction", AGENT_NAME, "ubo_analysis_engine", "kyc_risk_scoring_agent"],
            ),
        ],
        clarification_questions=[
            ClarificationQuestion(
                id="block_on_warning",
                question="Should warning-level findings also block onboarding?",
                type="boolean", required=False, maps_to="block_on_warning",
            ),
            ClarificationQuestion(
                id="client_type",
                question="What is the client type (e.g. corporate, individual, high_net_worth)?",
                type="string", required=False, maps_to="client_type",
            ),
            ClarificationQuestion(
                id="onboarding_type",
                question="What is the onboarding type (e.g. simplified, full, enhanced)?",
                type="string", required=False, maps_to="onboarding_type",
            ),
        ],
        configuration_parameters=[
            ConfigurationParameter(name="temperature", type=IOFieldType.NUMBER, default=0.0,
                                   description="Sampling temperature; 0 for deterministic mapping."),
            ConfigurationParameter(name="max_output_tokens", type=IOFieldType.INTEGER, default=4096,
                                   description="Maximum tokens for the model's JSON response."),
            ConfigurationParameter(name="policy_path", type=IOFieldType.STRING, default=None, required=False,
                                   description="Path to a KYC policy JSON; default bundled policy if unset."),
            ConfigurationParameter(name="block_on_warning", type=IOFieldType.BOOLEAN, default=False,
                                   description="If True, warnings also block onboarding."),
            ConfigurationParameter(name="min_field_confidence", type=IOFieldType.NUMBER, default=0.0,
                                   description="Field mappings below this confidence are treated as absent."),
        ],
        tech_stack=["python-3.12", "pydantic-v2", "azure-openai"],
        integrations=[
            Integration(name="azure_openai", description="LLM field mapping.", required=True),
        ],
    )

    # ----- lifecycle hooks ------------------------------------------------- #

    async def validate_input(self, agent_input: AgentInput) -> KYCValidationRequest:
        try:
            return KYCValidationRequest.model_validate(agent_input.data)
        except ValidationError as exc:
            raise ValidationException(
                f"Invalid input for '{AGENT_NAME}': {exc.errors(include_url=False)}",
                phase="input",
                agent=AGENT_NAME,
            ) from exc

    async def execute(
        self, payload: KYCValidationRequest, context: ExecutionContext
    ) -> dict[str, Any]:
        config = self._resolve_config(context)
        policy = self._load_policy(payload, config)
        user_prompt = self._build_user_prompt(payload, policy)

        try:
            mapping = await self.structured(
                context,
                system=_system_prompt(),
                prompt=user_prompt,
                schema=PolicyFieldMapping,
                **config.llm_kwargs(),
            )
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            raise AgentException(
                f"LLM returned an invalid field mapping for '{AGENT_NAME}': {exc}",
                agent=AGENT_NAME,
            ) from exc

        evaluation = PolicyEngine(policy).evaluate(
            mapping.extracted_policy_fields,
            context=PolicyContext(
                jurisdiction=payload.jurisdiction,
                onboarding_type=payload.onboarding_type,
                client_type=payload.client_type,
            ),
            block_on_warning=config.block_on_warning,
            min_field_confidence=config.min_field_confidence,
        )

        response = KYCValidationResponse(
            is_blocking=evaluation.is_blocking,
            missing_items=evaluation.missing_items,
            reason=evaluation.reason,
            extracted_policy_fields=mapping.extracted_policy_fields,
            compliance_gaps=evaluation.compliance_gaps,
            recommendations=evaluation.recommendations,
        )

        context.logger.info(
            "kyc_validator.validated",
            extra={
                "event": "kyc_validator.validated",
                "agent": AGENT_NAME,
                "correlation_id": context.correlation_id,
                "policy": policy.policy_name,
                "policy_version": policy.version,
                "is_blocking": response.is_blocking,
                "missing": len(response.missing_items),
                "gaps": len(response.compliance_gaps),
            },
        )
        return response.model_dump()

    async def validate_output(self, result: Any) -> dict[str, Any]:
        return KYCValidationResponse.model_validate(result).model_dump()

    # ----- internals ------------------------------------------------------- #

    @staticmethod
    def _resolve_config(context: ExecutionContext) -> KYCValidatorConfig:
        overrides = context.extra.get(AGENT_NAME, {})
        return KYCValidatorConfig(**overrides)

    @staticmethod
    def _load_policy(payload: KYCValidationRequest, config: KYCValidatorConfig) -> KYCPolicy:
        if payload.kyc_policy is not None:
            return payload.kyc_policy
        if config.policy_path:
            return _load_policy_file(config.policy_path)
        return _load_policy_file(str(_DEFAULT_POLICY_PATH))

    @staticmethod
    def _build_user_prompt(payload: KYCValidationRequest, policy: KYCPolicy) -> str:
        catalog = [
            {
                "name": f.name,
                "description": f.description,
                **({"allowed_values": f.allowed_values} if f.allowed_values else {}),
            }
            for f in policy.fields
        ]
        inputs = {
            "entities": [e.model_dump() for e in payload.entities],
            "ownership_relationships": [r.model_dump() for r in payload.ownership_relationships],
            "ubo_registry": [u.model_dump() for u in payload.ubo_registry],
        }
        context_block = {
            "jurisdiction": payload.jurisdiction,
            "onboarding_type": payload.onboarding_type,
            "client_type": payload.client_type,
        }
        return (
            f"POLICY FIELD CATALOG:\n{json.dumps(catalog, ensure_ascii=False)}\n\n"
            f"CONTEXT:\n{json.dumps(context_block, ensure_ascii=False)}\n\n"
            f"EXTRACTED KYC DATA:\n{json.dumps(inputs, ensure_ascii=False)}\n\n"
            f"SOURCE DOCUMENT TEXT:\n{payload.source_document_text or '(none provided)'}"
        )


__all__ = ["KYCPolicyCompletenessValidator", "AGENT_NAME"]
