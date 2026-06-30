# KYC Policy Completeness Validator

Second production agent on the Agent Launchpad platform. It validates the
structured KYC data produced by the **Entity Extraction Agent** against a
configurable KYC ingestion policy and decides whether onboarding / risk analysis
should be **blocked** because mandatory pre-KYC information is missing.

> Category: Quality & Compliance. Built on the canonical Template / Entity
> Extraction pattern.

```
Input (from Entity Extraction)                 Output
{                                              {
  "entities": [...],                             "is_blocking": true,
  "ownership_relationships": [...],              "missing_items": [...],
  "ubo_registry": [...],                         "reason": "Onboarding blocked: ...",
  "source_document_text": "...",                 "extracted_policy_fields": { ... },
  "kyc_policy": {...}|null,                       "compliance_gaps": [...],
  "jurisdiction"|"onboarding_type"|"client_type"  "recommendations": [...]
}                                              }
```

---

## Purpose

Onboarding must not proceed to risk scoring while mandatory KYC information is
incomplete. This agent enforces that gate. It detects missing required fields,
conditional requirements, undeclared mandatory items, disallowed values, and
broken field dependencies, then produces a structured, actionable result and a
single `is_blocking` decision.

---

## Architecture

`KYCPolicyCompletenessValidator` extends `LLMAgent[KYCValidationRequest]`. The
critical design separation:

- **The LLM only maps evidence to policy fields.** Given the extracted
  entities/ownership/UBOs, the source text, and a catalog of policy fields, it
  returns a `PolicyFieldExtraction` per field (present? value? evidence?
  confidence?). It makes **no** compliance decisions.
- **The deterministic `PolicyEngine` makes every decision.** It is pure,
  LLM-free, and fully reproducible — the same mappings always yield the same
  `is_blocking`, `missing_items`, and `compliance_gaps`.

```
entities/ownership/ubos + source text
        │
        ▼  LLM (structured)  → PolicyFieldMapping { extracted_policy_fields }
        │
        ▼  PolicyEngine.evaluate(policy, context)   ← deterministic, no LLM
        ▼
KYCValidationResponse { is_blocking, missing_items, reason, extracted_policy_fields, compliance_gaps, recommendations }
```

Folder layout:

```
kyc_validator/
├── __init__.py
├── agent.py                    # KYCPolicyCompletenessValidator (LLMAgent)
├── models.py                   # all strict models (consumed shapes, policy, findings, I/O)
├── policy_engine.py            # deterministic PolicyEngine
├── schemas.py                  # IOField metadata derived from models
├── config.py                   # KYCValidatorConfig
├── prompt.txt                  # production mapping prompt (external)
├── kyc_ingestion_policy.json   # bundled default policy (28 fields)
├── spec.json                   # generated metadata
├── contract.json               # generated composition contract
├── README.md
└── tests/test_agent.py
```

---

## Policy Engine

`PolicyEngine` is deterministic and independent of the LLM. It supports five rule
types per policy field:

| Rule | Meaning |
|---|---|
| `required` | The field must be present. |
| `required_if` | Becomes required when a context value (`jurisdiction`/`onboarding_type`/`client_type`) or another field's value matches a trigger. |
| `must_be_declared` | Must be *explicitly* declared; absence is always a gap (stronger than required). |
| `allowed_values` | A present value must be in the permitted set. |
| `field_dependencies` | If the field is present, its dependencies must be present too. |

Fields may be scoped with `applies_to_client_types` / `applies_to_onboarding_types`;
non-applicable fields are skipped. A field's `severity` (`blocking`/`warning`)
controls whether a violation blocks; `block_on_warning` can escalate warnings.

Presence is driven by the LLM's `present` flag, gated by `min_field_confidence`
and a minimal null-sentinel check — note that legitimate enumerated values like
`pep_status="none"` or `sanctions_screening="clear"` count as **declared**, not
absent.

The bundled `kyc_ingestion_policy.json` ships 28 corporate-KYC fields and is fully
configurable: pass a `kyc_policy` in the request, point `policy_path` at a file,
or edit the default.

---

## Inputs

| Field | Required | Semantic type | Notes |
|---|---|---|---|
| `entities` | ✅ | `kyc.entities` | From Entity Extraction. |
| `ownership_relationships` | ✅ | `kyc.ownership_relationships` | From Entity Extraction. |
| `ubo_registry` | ✅ | `kyc.ubo_registry` | From Entity Extraction. |
| `source_document_text` | — | `document.text` | For evidence mapping. |
| `kyc_policy` | — | `kyc.policy` | Defaults to bundled policy. |
| `jurisdiction`/`onboarding_type`/`client_type` | — | `kyc.*` | Drive conditional rules. |

The consumed entity/ownership/UBO shapes are defined **locally** (not imported
from the Entity Extraction package): wiring compatibility is guaranteed by the
shared semantic types in `contract.json`, so the agents stay independently
deployable.

## Outputs

`is_blocking` (bool), `missing_items` (`MissingItem[]`), `reason` (str),
`extracted_policy_fields` (`{field: PolicyFieldExtraction}`), `compliance_gaps`
(`ComplianceGap[]`), `recommendations` (`str[]`). All strictly typed — no generic
dicts.

---

## Workflow Dependencies

`depends_on`: **`entity_extraction`**. `enables`:
`missing_information_email_drafter`, `ubo_analysis_engine`,
`kyc_risk_scoring_agent`. `workflow_position`: `validation_gate`.

Supported pipelines (declared in metadata + contract):

```
entity_extraction → kyc_validator → missing_information_email_drafter
entity_extraction → kyc_validator → ubo_analysis_engine → kyc_risk_scoring_agent
```

The Workflow Composer can wire these automatically: the validator consumes
`kyc.entities`/`kyc.ownership_relationships`/`kyc.ubo_registry`, which the Entity
Extraction Agent produces under the same semantic types.

```python
from agent_library.kyc_validator.contract import build_contract
validator = build_contract()
validator.can_follow([entity_extraction_contract])    # True
```

A downstream agent keyed on `kyc.is_blocking` (e.g. the email drafter) can branch
on the validator's decision.

---

## Compatibility with Entity Extraction

The Entity Extraction Agent emits `{entities, ownership_relationships,
ubo_registry}`; this agent consumes exactly those keys (same names, same semantic
types). In a workflow, the executor merges the extractor's output into state and
the validator reads it directly — no adapter needed.

---

## Testing

```bash
pytest agent_library/kyc_validator/tests -v
```

Covers the deterministic engine (required, required_if, must_be_declared,
allowed_values, dependencies, confidence gating) plus agent-level happy path,
missing fields, empty inputs, malformed extraction, invalid LLM response,
metadata/spec sync, contract sync + dependency wiring, discovery, and workflow
execution — all against a `StubLLMClient` (no Azure credentials needed).

Regenerate artifacts after changing metadata, models, or the vocabulary:

```bash
python -c "import json; from agent_library.kyc_validator import KYCPolicyCompletenessValidator as A; \
open('agent_library/kyc_validator/spec.json','w').write(json.dumps(A.metadata.model_dump(mode='json'), indent=2)+'\n')"
python -m agent_library.kyc_validator.contract
```
