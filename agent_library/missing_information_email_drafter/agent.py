"""Missing Information Email Drafter — production agent.

Consumes the KYC Policy Completeness Validator's findings and drafts a
professional, client-facing email requesting the missing information. Terminal
agent in the KYC completeness pipeline; human-in-the-loop (an analyst reviews the
draft before sending).

Built on the canonical LLMAgent pattern: typed contracts, model-derived metadata,
the four lifecycle hooks, discovery-friendly, LLM via the injected client. The
"plain text, no HTML" guarantee is enforced deterministically by the
``EmailSubject``/``EmailBody`` models, not left to the LLM.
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

from agent_library.missing_information_email_drafter.config import EmailDrafterConfig
from agent_library.missing_information_email_drafter.models import (
    EmailBody,
    EmailDraft,
    EmailDraftRequest,
    EmailDraftResponse,
    EmailSubject,
    MissingItemInput,
    MissingItemRequest,
)
from agent_library.missing_information_email_drafter.schemas import (
    PRODUCED_OUTPUTS,
    REQUIRED_INPUTS,
)

AGENT_NAME = "missing_information_email_drafter"
_PROMPT_PATH = Path(__file__).with_name("prompt.txt")


@lru_cache(maxsize=1)
def _system_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()


class MissingInformationEmailDrafter(LLMAgent[EmailDraftRequest]):
    """Drafts a client-facing email requesting missing KYC information."""

    metadata = AgentMetadata(
        agent_name=AGENT_NAME,
        version="1.0",
        category="Quality & Compliance",
        description=(
            "Drafts professional, client-facing emails requesting missing KYC "
            "details, converting KYC validator findings into a clear bulleted "
            "request with concise compliance language and a Compliance Team "
            "sign-off. Human-in-the-loop: an analyst reviews the draft before send."
        ),
        kind=AgentKind.LLM,
        capabilities=[
            Capability(name="email_drafting", description="Draft professional client emails."),
            Capability(name="compliance_communication", description="Phrase KYC requests in compliance-safe language."),
            Capability(name="findings_to_requests", description="Convert validator findings into client requests."),
        ],
        keywords=[
            "kyc", "compliance", "email", "client-communication", "onboarding",
            "missing-information", "drafting", "remediation", "outreach",
        ],
        business_use_cases=[
            "Request outstanding KYC documents from a client during onboarding.",
            "Turn a blocked completeness check into an actionable client email.",
            "Standardise compliance outreach with a reviewable draft.",
        ],
        required_inputs=REQUIRED_INPUTS,
        produced_outputs=PRODUCED_OUTPUTS,
        trigger_conditions=[
            TriggerCondition(
                description="KYC validation is blocking and the client must be asked for missing info.",
                when_keywords=["missing", "kyc", "request", "onboarding", "incomplete"],
                when_inputs_present=["missing_items"],
            ),
        ],
        compatible_agents=["kyc_validator", "entity_extraction"],
        enables_agents=[],  # terminal: produces a draft for human review
        workflow_patterns=[
            WorkflowPattern(
                name="kyc_completeness_outreach",
                description="Extract, validate completeness, then draft a request for missing info.",
                sequence=["entity_extraction", "kyc_validator", AGENT_NAME],
            ),
        ],
        clarification_questions=[
            ClarificationQuestion(
                id="tone",
                question="What tone should the email use: formal or friendly_professional?",
                type="string", required=False, maps_to="tone",
            ),
            ClarificationQuestion(
                id="signoff_name",
                question="What name should sign off the email (e.g. 'Compliance Team')?",
                type="string", required=False, maps_to="signoff_name",
            ),
        ],
        configuration_parameters=[
            ConfigurationParameter(name="temperature", type=IOFieldType.NUMBER, default=0.3,
                                   description="Sampling temperature for the draft."),
            ConfigurationParameter(name="max_output_tokens", type=IOFieldType.INTEGER, default=2048,
                                   description="Maximum tokens for the model's JSON response."),
            ConfigurationParameter(name="tone", type=IOFieldType.STRING, default="formal",
                                   description="Email tone: formal or friendly_professional."),
            ConfigurationParameter(name="signoff_name", type=IOFieldType.STRING, default="Compliance Team",
                                   description="Name used in the email sign-off."),
            ConfigurationParameter(name="always_require_review", type=IOFieldType.BOOLEAN, default=True,
                                   description="Always flag the draft for analyst review before sending."),
        ],
        tech_stack=["python-3.12", "pydantic-v2", "azure-openai"],
        integrations=[
            Integration(name="azure_openai", description="LLM email drafting.", required=True),
        ],
    )

    # ----- lifecycle hooks ------------------------------------------------- #

    async def validate_input(self, agent_input: AgentInput) -> EmailDraftRequest:
        try:
            return EmailDraftRequest.model_validate(agent_input.data)
        except ValidationError as exc:
            raise ValidationException(
                f"Invalid input for '{AGENT_NAME}': {exc.errors(include_url=False)}",
                phase="input",
                agent=AGENT_NAME,
            ) from exc

    async def execute(
        self, payload: EmailDraftRequest, context: ExecutionContext
    ) -> dict[str, Any]:
        config = self._resolve_config(context)

        # No outstanding items -> deterministic "all received" note (no LLM call).
        if not payload.missing_items:
            response = self._no_missing_items_response(payload, config)
            self._log(context, payload, response)
            return response.model_dump()

        try:
            draft = await self.structured(
                context,
                system=_system_prompt(),
                prompt=self._build_user_prompt(payload, config),
                schema=EmailDraft,
                **config.llm_kwargs(),
            )
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            raise AgentException(
                f"LLM returned an invalid email draft for '{AGENT_NAME}': {exc}",
                agent=AGENT_NAME,
            ) from exc

        subject = self._safe_subject(draft.subject, payload)
        body_src = (draft.body or "").strip() or self._fallback_body(payload, config)
        body = EmailBody(text=body_src).text
        requested = draft.requested_items or self._synthesize_requests(payload)
        compliance_summary = (
            draft.compliance_summary
            or payload.reason
            or f"{len(payload.missing_items)} outstanding KYC item(s) requested from the client."
        )

        response = EmailDraftResponse(
            subject=subject,
            body=body,
            requested_items=requested,
            compliance_summary=compliance_summary,
            review_required=config.always_require_review,
        )
        self._log(context, payload, response)
        return response.model_dump()

    async def validate_output(self, result: Any) -> dict[str, Any]:
        return EmailDraftResponse.model_validate(result).model_dump()

    # ----- internals ------------------------------------------------------- #

    @staticmethod
    def _resolve_config(context: ExecutionContext) -> EmailDrafterConfig:
        overrides = context.extra.get(AGENT_NAME, {})
        return EmailDrafterConfig(**overrides)

    @staticmethod
    def _greeting_name(payload: EmailDraftRequest) -> str:
        return payload.client_name or "Valued Client"

    def _safe_subject(self, raw: str, payload: EmailDraftRequest) -> str:
        candidate = (raw or "").strip() or self._default_subject(payload)
        return EmailSubject(text=candidate).text

    @staticmethod
    def _default_subject(payload: EmailDraftRequest) -> str:
        who = payload.client_name or "your onboarding"
        return f"Action required: outstanding information for {who}"

    def _build_user_prompt(self, payload: EmailDraftRequest, config: EmailDrafterConfig) -> str:
        items = [
            {
                "field_name": item.field_name,
                "description": item.description,
                "explanation": payload.missing_item_explanations.get(item.field_name),
            }
            for item in payload.missing_items
        ]
        brief = {
            "client_name": payload.client_name,
            "source_document": payload.source_doc,
            "validator_reason": payload.reason,
            "relationship_manager": payload.relationship_manager,
            "analyst_name": payload.analyst_name,
            "jurisdiction": payload.jurisdiction,
            "onboarding_type": payload.onboarding_type,
            "tone": config.tone,
            "signoff_name": config.signoff_name,
        }
        return (
            f"BRIEF:\n{json.dumps(brief, ensure_ascii=False)}\n\n"
            f"MISSING ITEMS:\n{json.dumps(items, ensure_ascii=False)}"
        )

    def _synthesize_requests(self, payload: EmailDraftRequest) -> list[MissingItemRequest]:
        out: list[MissingItemRequest] = []
        for item in payload.missing_items:
            explanation = payload.missing_item_explanations.get(item.field_name) or item.description
            label = item.field_name.replace("_", " ")
            out.append(
                MissingItemRequest(
                    field_name=item.field_name,
                    request_text=f"Please provide {label}.",
                    reason=explanation or "Required to complete KYC onboarding checks.",
                )
            )
        return out

    def _fallback_body(self, payload: EmailDraftRequest, config: EmailDrafterConfig) -> str:
        lines = [f"Dear {self._greeting_name(payload)},", ""]
        lines.append(
            "To continue with your onboarding, we need a few additional pieces of "
            "information to complete our standard KYC checks:"
        )
        lines.append("")
        for item in payload.missing_items:
            label = item.field_name.replace("_", " ")
            note = payload.missing_item_explanations.get(item.field_name) or item.description
            lines.append(f"- {label}" + (f" ({note})" if note else ""))
        lines += [
            "",
            "Once we receive these, we can proceed. Please reply to this email with "
            "the requested details or let us know if you have any questions.",
            "",
            "Kind regards,",
            config.signoff_name,
        ]
        return "\n".join(lines)

    def _no_missing_items_response(
        self, payload: EmailDraftRequest, config: EmailDrafterConfig
    ) -> EmailDraftResponse:
        body = (
            f"Dear {self._greeting_name(payload)},\n\n"
            "Thank you — we have received all the information required to complete "
            "your KYC onboarding checks at this time. No further action is needed "
            "from you right now; we will be in touch if anything else is required.\n\n"
            "Kind regards,\n"
            f"{config.signoff_name}"
        )
        return EmailDraftResponse(
            subject=EmailSubject(text="KYC onboarding: all required information received").text,
            body=EmailBody(text=body).text,
            requested_items=[],
            compliance_summary="No outstanding KYC items; nothing to request from the client.",
            review_required=config.always_require_review,
        )

    @staticmethod
    def _log(context: ExecutionContext, payload: EmailDraftRequest, response: EmailDraftResponse) -> None:
        context.logger.info(
            "email_drafter.drafted",
            extra={
                "event": "email_drafter.drafted",
                "agent": AGENT_NAME,
                "correlation_id": context.correlation_id,
                "missing_items": len(payload.missing_items),
                "requested_items": len(response.requested_items),
                "review_required": response.review_required,
            },
        )


__all__ = ["MissingInformationEmailDrafter", "AGENT_NAME"]
