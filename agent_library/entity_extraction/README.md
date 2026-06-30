# Entity Extraction Agent

First production agent on the Agent Launchpad platform. It extracts **entities**,
**ownership relationships**, and **UBO (Ultimate Beneficial Owner) records** from
corporate KYC document text into structured JSON for SQL persistence and graph
analysis. It is built strictly on the golden **Template Agent** pattern.

> Origin: JPMC KYC Risk Pre-Screening (UBO GraphRAG). Vertical: Finance.

```
Input                                  Output
{                                      {
  "document_text": "...",                "entities": [ {entity_id, entity_name, ...} ],
  "filename": "acme.pdf",                "ownership_relationships": [ {relationship_id, parent_entity_id, child_entity_id, ...} ],
  "source_document_id": "DOC-1"          "ubo_registry": [ {ubo_id, full_name, linked_entity_ids, ...} ],
}                                        "extraction_confidence": 0.9
                                       }
```

---

## Folder Structure

```
entity_extraction/
├── __init__.py        # imports the agent so discovery finds it
├── agent.py           # EntityExtractionAgent (LLMAgent) + deterministic ID helpers
├── models.py          # Entity / OwnershipRelationship / UBO / Response / Request
├── schemas.py         # derives IOField metadata FROM the models
├── config.py          # EntityExtractionConfig — env-overridable tunables
├── contract.py        # AgentContract model + composer helpers + builder
├── prompt.txt         # production extraction prompt (external)
├── spec.json          # serialized AgentMetadata (generated; tested in sync)
├── contract.json      # composition contract (generated; tested in sync)
├── README.md
└── tests/
    └── test_agent.py  # self-contained pytest suite
```

---

## Architecture

`EntityExtractionAgent` extends `LLMAgent[EntityExtractionRequest]`. It declares a
fully-populated `metadata` block (enforced at import) and implements the three
lifecycle hooks. LLM access is via the framework's injected client
(`self.structured(...)`), never a provider SDK — so it runs against a stub in
tests and Azure OpenAI in production with no code change.

Key patterns carried from the template:

- **Models are the single source of truth.** `schemas.py` derives the
  `required_inputs`/`produced_outputs` metadata, and `contract.py` derives the
  composition contract, from the Pydantic models. Tests fail if they drift.
- **`spec.json` and `contract.json` are generated, not authored.**
- **No `@register`, no import-time side effects** — the loader registers the
  agent into whichever registry the platform supplies.

---

## Lifecycle

```
AgentInput { document_text, filename?, source_document_id? }
   │
   ▼  validate_input()   EntityExtractionRequest.model_validate(...)   → ValidationException(phase="input") on bad input
   ▼  execute()          self.structured(system=prompt.txt, schema=EntityExtractionResponse)
   │                     └─ non-conforming model output → AgentException
   │                     then post-process: assign deterministic IDs, resolve name→id links
   ▼  validate_output()  EntityExtractionResponse.model_validate(...).model_dump()
   ▼
AgentOutput { status: SUCCESS, data: {entities, ownership_relationships, ubo_registry, extraction_confidence} }
```

A document with no findings is a **success with empty arrays**, not a failure.
Only invalid input or a non-conforming LLM response produce a failed output.

---

## Deterministic IDs (SHA1)

When source IDs are absent the agent generates stable, reproducible IDs so the
same document always yields the same graph nodes/edges across runs and processes:

| Record | ID | Hash inputs |
|---|---|---|
| Entity | `ENT_<sha1>` | normalised `entity_name` + `jurisdiction` |
| Relationship | `REL_<sha1>` | resolved `parent_id` + `child_id` + `control_type` |
| UBO | `UBO_<sha1>` | `full_name` + `passport_number` (strongest natural key) |

Names are normalised (lowercased, whitespace-collapsed) before hashing, so
`"Acme  Holdings Ltd"` and `"acme holdings ltd"` map to the same ID. The
relationships' `parent_entity_name`/`child_entity_name` and the UBOs'
`linked_entities` are resolved to these entity IDs, producing a connected graph
ready for persistence. Hash length is configurable (`id_hash_length`).

---

## Prompt

The production extraction prompt lives in **`prompt.txt`** (loaded and cached at
runtime, used as the system message). It enforces:

- **Strict JSON** output with exactly the four required keys, arrays always present.
- **Anti-hallucination**: extract only what's stated; unknown fields are `null`;
  no invented names/numbers/dates; relationship/UBO names must appear in `entities`.
- **Confidence scoring** per record (0–1) plus a document-level
  `extraction_confidence`.
- **Ownership and UBO** extraction guidance (incl. indirect ownership tracing).

Edit `prompt.txt` to tune extraction behaviour without touching code.

---

## Configuration

Env-overridable with the `AGENT_ENTITY_EXTRACTION_` prefix; each field maps 1:1 to
a `configuration_parameters` metadata entry (asserted by a test):

```bash
AGENT_ENTITY_EXTRACTION_TEMPERATURE=0
AGENT_ENTITY_EXTRACTION_MAX_OUTPUT_TOKENS=4096
AGENT_ENTITY_EXTRACTION_ID_HASH_LENGTH=16
AGENT_ENTITY_EXTRACTION_MIN_CONFIDENCE=0.4
AGENT_ENTITY_EXTRACTION_INCLUDE_LOW_CONFIDENCE=false
```

The Azure endpoint/deployment come from the framework's global `Settings`. Per-run
overrides are supported via `context.extra["entity_extraction"]`.

---

## Composition Contract

`contract.json` lets the Workflow Composer wire this agent automatically. It
consumes `document.text` and produces `kyc.entities`,
`kyc.ownership_relationships`, and `kyc.ubo_registry` (canonical semantic types),
so an upstream ingestion agent connects by meaning rather than by field name:

```python
from agent_library.entity_extraction.contract import build_contract
extractor = build_contract()
extractor.can_follow([ingestion_contract])          # True
extractor.input_map_from([ingestion_contract])      # {"document_text": "text"}
```

Intended pipeline: `document_ingestion_agent → entity_extraction → ubo_graph_builder → kyc_risk_scoring_agent`.

Regenerate artifacts after changing metadata, models, or the vocabulary:

```bash
python -c "import json; from agent_library.entity_extraction import EntityExtractionAgent as A; \
open('agent_library/entity_extraction/spec.json','w').write(json.dumps(A.metadata.model_dump(mode='json'), indent=2)+'\n')"
python -m agent_library.entity_extraction.contract
```

---

## Testing

```bash
pytest agent_library/entity_extraction/tests -v
```

Covers happy path, malformed document, empty document, invalid LLM response,
empty extraction, deterministic ID generation (incl. stability across runs),
metadata/spec sync, contract sync + composition wiring, registry registration,
dynamic discovery, and workflow execution — all against a `StubLLMClient`, so no
Azure credentials are required.
