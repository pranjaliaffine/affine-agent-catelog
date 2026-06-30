# Document Ingestion Agent

A reusable, **domain-independent** source agent. It normalizes uploaded files into
structured document content that any downstream workflow can consume — KYC, legal,
insurance, healthcare, HR, vendor onboarding, research. It is the entry point of
most pipelines.

> Category: Document & Data. Built on the canonical Template / Entity Extraction
> pattern; inherits `BaseAgent` (deterministic core, runs offline).

```
Input                              Output
{                                  {
  "file_path": "/uploads/x.pdf",     "document_id": "DOC_…", "document_type": "pdf",
  "filename": "x.pdf",               "mime_type": "application/pdf", "language": "en",
  "source_document_id": null,        "text_content": "…", "metadata": { … },
  "project_id": "proj-1",            "chunks": [ … ], "ocr_applied": false,
  "mime_type": null                  "extraction_confidence": 0.95, "fingerprint": "sha256:…"
}                                  }
```

---

## Purpose & Supported Inputs

Detect type, extract text + metadata, OCR scanned inputs, detect language,
normalize, chunk, and emit a deterministic `document_id` + content `fingerprint`.

Supported: **PDF, DOCX, TXT, CSV, XLSX, PNG, JPG, JPEG**.

---

## Architecture

```
file_path
   │ read bytes + fingerprint (sha256)
   ▼ detect type (MIME → extension)
   ▼ parse (file_parsers): PyMuPDF / python-docx / openpyxl / csv  → text + metadata + needs_ocr
   ▼ OCR if needed & enabled (ocr_service): Azure Doc Intelligence | Tesseract | injected stub
   ▼ normalize text · detect language (heuristic | optional LLM) · estimate confidence
   ▼ chunk (chunking): fixed | semantic | graphrag
   ▼
DocumentIngestionResponse
```

Folder layout:

```
document_ingestion/
├── __init__.py
├── agent.py            # DocumentIngestionAgent (BaseAgent)
├── models.py           # strict models + DocumentType/ChunkStrategy enums
├── file_parsers.py     # type detection + per-format parsers (lazy imports)
├── ocr_service.py      # OCR abstraction: Azure / Tesseract / Stub + factory
├── chunking.py         # reusable chunking service (fixed / semantic / graphrag)
├── schemas.py          # IOField metadata derived from models
├── config.py           # DocumentIngestionConfig
├── prompt.txt          # optional LLM language-detection prompt
├── spec.json           # generated metadata
├── contract.json       # generated composition contract
├── README.md
└── tests/test_agent.py
```

---

## Parsers

`file_parsers.py` detects type from MIME (then extension) and dispatches to a
per-format parser. Heavy libraries are **lazy-imported**, so the package imports
without them and raises a clear `ParsingError` only when a format is actually
used:

| Type | Library | Notes |
|---|---|---|
| PDF | PyMuPDF (`fitz`) | Extracts the text layer; flags `needs_ocr` if a page yields almost no text (scanned). |
| DOCX | python-docx | Paragraphs + table cells. |
| XLSX | openpyxl | Per-sheet cell text. |
| CSV | stdlib `csv` | Rows joined. |
| TXT | — | UTF-8 with replacement. |
| PNG/JPG/JPEG | — | No text layer; deferred to OCR. |

---

## OCR

`ocr_service.py` defines the `OCREngine` protocol and three implementations —
**Azure Document Intelligence**, **Tesseract** (local fallback), and **StubOCR**
(deterministic, for tests). OCR is **optional and configurable**:

- Triggered only when a parser flags `needs_ocr` (scanned PDF / image) **and**
  `ocr_enabled` is true.
- The engine is chosen by `ocr_provider`, or a pre-built engine can be injected
  via `context.extra["document_ingestion_ocr"]` (used in tests).
- OCR failures are **best-effort, never fatal** — they're logged and ingestion
  continues with whatever text was available.

---

## Chunking

`chunking.py` is a reusable service with three deterministic strategies:

| Strategy | Behaviour |
|---|---|
| `fixed` | Fixed-size character windows with overlap. |
| `semantic` | Packs paragraph boundaries up to a size budget (no mid-thought splits). |
| `graphrag` | Semantic packing with a larger window + section/heading metadata, for GraphRAG indexing. |

Chunk IDs are deterministic (`CHK_<sha1>`), so re-ingesting yields identical IDs.

---

## Inputs / Outputs

**Inputs:** `file_path` (required), `filename`, `source_document_id`, `project_id`,
`mime_type`.

**Outputs:** `document_id`, `document_type`, `mime_type`, `language`,
`text_content`, `metadata` (`DocumentMetadata`), `chunks` (`DocumentChunk[]`),
`ocr_applied`, `extraction_confidence`, `fingerprint`. All strictly typed —
parser-specific extras live in a typed `metadata.properties: dict[str, str]`.

---

## Workflow Dependencies

Source agent. `depends_on`: none. `workflow_position`:
`{can_start: true, can_end: false, preferred_stage: "ingestion"}`. `enables`:
`entity_extraction`, `graphrag_index_agent`, `document_classification_agent`,
`risk_analysis_agent`.

Supported pipelines (declared in metadata + contract):

```
document_ingestion → entity_extraction → kyc_validator
document_ingestion → graphrag_index_agent
document_ingestion → document_classification_agent
```

---

## Compatibility with Entity Extraction

This agent produces `text_content` under the semantic type **`document.text`** —
exactly what the Entity Extraction Agent consumes for its `document_text` input.
The Workflow Composer wires them automatically:

```python
from agent_library.document_ingestion.contract import build_contract as ingestion
from agent_library.entity_extraction.contract import build_contract as extraction
extraction().can_follow([ingestion()])            # True
extraction().input_map_from([ingestion()])        # {"document_text": "text_content"}
```

---

## Testing

```bash
pytest agent_library/document_ingestion/tests -v
```

Covers real PDF/DOCX/TXT/CSV/XLSX parsing, image OCR (via `StubOCR`), malformed /
empty / missing / unsupported files, all three chunking strategies (with
deterministic IDs), metadata/spec sync, contract sync + entity-extraction wiring,
discovery, and workflow execution. No Tesseract binary or cloud credentials
required.

Regenerate artifacts after changes:

```bash
python -c "import json; from agent_library.document_ingestion import DocumentIngestionAgent as A; \
open('agent_library/document_ingestion/spec.json','w').write(json.dumps(A.metadata.model_dump(mode='json'), indent=2)+'\n')"
python -m agent_library.document_ingestion.contract
```
