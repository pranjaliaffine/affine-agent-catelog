# Missing Information Email Drafter

Production agent that converts the **KYC Policy Completeness Validator's** findings
into a professional, client-facing email requesting the missing information. It is
the terminal step of the KYC completeness pipeline and is **human-in-the-loop**:
an analyst reviews and edits the draft before it is sent.

> Category: Quality & Compliance. Built on the canonical Entity Extraction / KYC
> Validator pattern (`LLMAgent`).

```
Input (from KYC Validator + context)        Output
{                                            {
  "missing_items": [ {field_name, ...} ],      "subject": "Action required: ...",
  "reason": "Onboarding blocked: ...",          "body": "Dear Acme,\n\n- ...",
  "missing_item_explanations": { ... },         "requested_items": [ {field_name, request_text, reason} ],
  "client_name": "Acme Holdings Ltd",           "compliance_summary": "2 outstanding items.",
  "source_doc": "kyc_pack.pdf"                   "review_required": true
}                                            }
```

---

## Purpose

When KYC validation blocks onboarding because information is missing, this agent
turns the structured `missing_items` into a courteous, concise email that asks the
client for exactly those items and briefly explains why each is needed — without
giving legal advice and without HTML. The output is a **draft for analyst review**,
never an auto-sent message.

---

## Architecture

`MissingInformationEmailDrafter` extends `LLMAgent[EmailDraftRequest]`.

```
missing_items + reason + explanations + client_name
   │
   ├─ no items?  → deterministic "all information received" note (no LLM call)
   │
   ▼  LLM (structured) → EmailDraft { subject, body, requested_items, compliance_summary }
   ▼  EmailSubject / EmailBody validation → strips HTML, enforces plain text
   ▼  requested_items: use LLM's, else synthesize from missing_items
   ▼  review_required = always_require_review (default True)
   ▼
EmailDraftResponse
```

The **plain-text / no-HTML guarantee is deterministic**: `EmailSubject` and
`EmailBody` strip any HTML tags the model might emit, so it isn't left to prompt
compliance alone.

Folder layout:

```
missing_information_email_drafter/
├── __init__.py
├── agent.py        # MissingInformationEmailDrafter (LLMAgent)
├── models.py       # strict models incl. EmailSubject/EmailBody (plain-text guards)
├── schemas.py      # IOField metadata derived from models
├── config.py       # EmailDrafterConfig (tone, sign-off, review flag)
├── prompt.txt      # production drafting prompt (external)
├── spec.json       # generated metadata
├── contract.json   # generated composition contract
├── README.md
└── tests/test_agent.py
```

---

## Inputs

| Field | Required | Semantic type | Notes |
|---|---|---|---|
| `missing_items` | ✅ | `kyc.missing_items` | From the KYC validator. |
| `reason` | — | `kyc.block_reason` | Validator's blocking reason. |
| `missing_item_explanations` | — | `kyc.missing_item_explanations` | `{field_name: why}` analyst notes. |
| `client_name` | — | `kyc.client_name` | Recipient; falls back to a courteous generic greeting. |
| `source_doc` | — | `document.source_id` | Document the findings relate to. |
| `relationship_manager` / `analyst_name` / `jurisdiction` / `onboarding_type` | — | `kyc.*` | Optional context. |

Only `missing_items` is required, so the agent wires cleanly straight after the
validator; `client_name` and friends are seed/context with graceful fallbacks.

## Outputs

`subject` (str), `body` (plain-text str), `requested_items` (`MissingItemRequest[]`),
`compliance_summary` (str), `review_required` (bool, default `true`). Strictly
typed — no generic dicts.

---

## Workflow Dependencies

Terminal agent. `depends_on`: **`kyc_validator`**. `enables`: none.
`workflow_position`: `{can_start: false, can_end: true, preferred_stage: "client_communication"}`.

Supported pipeline (declared in metadata + contract):

```
entity_extraction → kyc_validator → missing_information_email_drafter
```

---

## Compatibility with the KYC Validator

The validator produces `missing_items` (semantic `kyc.missing_items`) and `reason`
(`kyc.block_reason`); this agent consumes exactly those. The Workflow Composer
wires them automatically:

```python
from agent_library.kyc_validator.contract import build_contract as validator
from agent_library.missing_information_email_drafter.contract import build_contract as drafter
drafter().can_follow([validator()])          # True
drafter().input_map_from([validator()])      # {"missing_items": "missing_items", "reason": "reason"}
```

When the validator reports `is_blocking = true`, this agent drafts the outreach;
when nothing is missing it returns a short "all information received" note instead.

---

## Testing

```bash
pytest agent_library/missing_information_email_drafter/tests -v
```

Covers happy path, multiple items, empty items (deterministic, no LLM), malformed
validator output, invalid LLM response, the no-HTML guarantee, fallback body,
metadata/spec sync, contract sync + validator wiring, discovery, and workflow
execution — all against a `StubLLMClient`.

Regenerate artifacts after changes:

```bash
python -c "import json; from agent_library.missing_information_email_drafter import MissingInformationEmailDrafter as A; \
open('agent_library/missing_information_email_drafter/spec.json','w').write(json.dumps(A.metadata.model_dump(mode='json'), indent=2)+'\n')"
python -m agent_library.missing_information_email_drafter.contract
```
