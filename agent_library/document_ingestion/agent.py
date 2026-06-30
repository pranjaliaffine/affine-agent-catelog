"""Document Ingestion Agent — reusable, domain-independent.

Normalises uploaded files (PDF/DOCX/TXT/CSV/XLSX/PNG/JPG/JPEG) into structured
document content for any downstream workflow (KYC, legal, insurance, healthcare,
HR, vendor onboarding, research). Deterministic core (parsing, hashing,
chunking); OCR is an optional, injectable abstraction; LLM is used only for
optional language detection (prompt in ``prompt.txt``).

Inherits ``BaseAgent`` directly: the work is deterministic and must run offline.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_library import (
    AgentException,
    AgentInput,
    AgentKind,
    AgentMetadata,
    BaseAgent,
    Capability,
    ClarificationQuestion,
    ConfigurationParameter,
    ExecutionContext,
    Integration,
    IOFieldType,
    TriggerCondition,
    ValidationException,
    WorkflowPattern,
)

from agent_library.document_ingestion import file_parsers
from agent_library.document_ingestion.chunking import chunk_text
from agent_library.document_ingestion.config import DocumentIngestionConfig
from agent_library.document_ingestion.models import (
    ChunkStrategy,
    DocumentIngestionRequest,
    DocumentIngestionResponse,
    DocumentMetadata,
    DocumentType,
    NormalizedDocument,
    OCRResult,
)
from agent_library.document_ingestion.ocr_service import (
    OCR_ENGINE_KEY,
    OCREngine,
    build_ocr_engine,
)
from agent_library.document_ingestion.schemas import PRODUCED_OUTPUTS, REQUIRED_INPUTS

AGENT_NAME = "document_ingestion"
DEFAULT_ID_HASH_LENGTH = 16
_LANG_EXCERPT_CHARS = 1200
_PROMPT_PATH = Path(__file__).with_name("prompt.txt")

# Small, dependency-free language heuristic by script + common stopwords.
_SCRIPT_RANGES = {
    "ar": (0x0600, 0x06FF),
    "ru": (0x0400, 0x04FF),
    "zh": (0x4E00, 0x9FFF),
    "ja": (0x3040, 0x30FF),
    "el": (0x0370, 0x03FF),
}
_EN_STOPWORDS = {"the", "and", "of", "to", "in", "is", "for", "this", "that", "with"}
_WORD = re.compile(r"[A-Za-z']+")


@lru_cache(maxsize=1)
def _lang_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()


def _fingerprint(file_bytes: bytes) -> str:
    return "sha256:" + hashlib.sha256(file_bytes).hexdigest()


def make_document_id(fingerprint: str, filename: str | None, *, length: int = DEFAULT_ID_HASH_LENGTH) -> str:
    digest = hashlib.sha1(f"{fingerprint}|{filename or ''}".encode("utf-8")).hexdigest()
    return f"DOC_{digest[:length]}"


def detect_language_heuristic(text: str) -> str:
    """Deterministic, dependency-free language guess. Returns ISO-639-1 or 'und'."""
    sample = text.strip()
    if not sample:
        return "und"
    counts = {lang: 0 for lang in _SCRIPT_RANGES}
    latin = 0
    for ch in sample[:2000]:
        cp = ord(ch)
        for lang, (lo, hi) in _SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[lang] += 1
        if "a" <= ch.lower() <= "z":
            latin += 1
    best_script = max(counts, key=counts.get)
    if counts[best_script] >= 5 and counts[best_script] >= latin:
        return best_script
    if latin > 0:
        words = {w.lower() for w in _WORD.findall(sample[:2000])}
        if words & _EN_STOPWORDS:
            return "en"
        return "en"  # latin script, default to English as the common case
    return "und"


class DocumentIngestionAgent(BaseAgent[DocumentIngestionRequest]):
    """Ingests uploaded files into normalized, chunked document content."""

    metadata = AgentMetadata(
        agent_name=AGENT_NAME,
        version="1.0",
        category="Document & Data",
        description=(
            "Ingests uploaded documents, detects file type, extracts text and "
            "metadata, runs OCR for scanned images/PDFs when needed, detects "
            "language, normalizes content, chunks it, and emits a deterministic "
            "document_id and fingerprint. Domain-independent and reusable across "
            "KYC, legal, insurance, healthcare, HR, vendor onboarding, and research."
        ),
        kind=AgentKind.RULE_BASED,
        capabilities=[
            Capability(name="document_type_detection", description="Detect file type from MIME/extension."),
            Capability(name="text_extraction", description="Extract raw text from documents."),
            Capability(name="metadata_extraction", description="Extract document metadata."),
            Capability(name="ocr", description="Optical character recognition for scanned inputs."),
            Capability(name="language_detection", description="Detect the document's language."),
            Capability(name="document_chunking", description="Chunk text for downstream indexing."),
            Capability(name="content_normalization", description="Normalize and fingerprint content."),
        ],
        keywords=[
            "document", "ingestion", "ocr", "pdf", "docx", "xlsx", "text-extraction",
            "chunking", "normalization", "graphrag", "preprocessing", "fingerprint",
        ],
        business_use_cases=[
            "Normalize uploaded files before any downstream extraction or analysis.",
            "Prepare documents for GraphRAG indexing.",
            "OCR scanned KYC/legal/insurance documents into searchable text.",
            "Chunk long documents for retrieval and LLM processing.",
        ],
        required_inputs=REQUIRED_INPUTS,
        produced_outputs=PRODUCED_OUTPUTS,
        trigger_conditions=[
            TriggerCondition(
                description="A file has been uploaded and must be normalized before processing.",
                when_keywords=["upload", "document", "file", "ingest", "ocr"],
                when_inputs_present=["file_path"],
            ),
        ],
        compatible_agents=["entity_extraction", "graphrag_index_agent", "document_classification_agent"],
        enables_agents=[
            "entity_extraction",
            "graphrag_index_agent",
            "document_classification_agent",
            "risk_analysis_agent",
        ],
        workflow_patterns=[
            WorkflowPattern(
                name="kyc_ingestion_pipeline",
                description="Ingest, extract entities, then validate KYC completeness.",
                sequence=[AGENT_NAME, "entity_extraction", "kyc_validator"],
            ),
            WorkflowPattern(
                name="graphrag_indexing",
                description="Ingest and chunk a document for GraphRAG indexing.",
                sequence=[AGENT_NAME, "graphrag_index_agent"],
            ),
            WorkflowPattern(
                name="classification_pipeline",
                description="Ingest then classify the document.",
                sequence=[AGENT_NAME, "document_classification_agent"],
            ),
        ],
        clarification_questions=[
            ClarificationQuestion(
                id="ocr_enabled",
                question="Run OCR on scanned PDFs and images?",
                type="boolean", required=False, maps_to="ocr_enabled",
            ),
            ClarificationQuestion(
                id="chunk_strategy",
                question="Which chunking strategy: fixed, semantic, or graphrag?",
                type="string", required=False, maps_to="chunk_strategy",
            ),
        ],
        configuration_parameters=[
            ConfigurationParameter(name="ocr_enabled", type=IOFieldType.BOOLEAN, default=True,
                                   description="Run OCR for scanned PDFs/images when needed."),
            ConfigurationParameter(name="ocr_provider", type=IOFieldType.STRING, default="tesseract",
                                   description="OCR backend: azure or tesseract."),
            ConfigurationParameter(name="ocr_text_threshold", type=IOFieldType.INTEGER, default=32,
                                   description="Below this many extracted chars, treat a PDF as scanned."),
            ConfigurationParameter(name="chunk_strategy", type=IOFieldType.STRING, default="fixed",
                                   description="Chunking strategy: fixed, semantic, or graphrag."),
            ConfigurationParameter(name="chunk_size", type=IOFieldType.INTEGER, default=1000,
                                   description="Target chunk size in characters."),
            ConfigurationParameter(name="chunk_overlap", type=IOFieldType.INTEGER, default=100,
                                   description="Overlap between fixed chunks in characters."),
            ConfigurationParameter(name="id_hash_length", type=IOFieldType.INTEGER, default=16,
                                   description="Hex length of generated IDs."),
            ConfigurationParameter(name="language_detection", type=IOFieldType.STRING, default="heuristic",
                                   description="Language detection mode: off, heuristic, or llm."),
        ],
        tech_stack=["python-3.12", "pydantic-v2", "pymupdf", "python-docx", "openpyxl", "pillow"],
        integrations=[
            Integration(name="azure_document_intelligence", description="Cloud OCR.", required=False),
            Integration(name="tesseract", description="Local OCR fallback.", required=False),
            Integration(name="azure_blob", description="Source file storage.", required=False),
        ],
    )

    # ----- lifecycle hooks ------------------------------------------------- #

    async def validate_input(self, agent_input: AgentInput) -> DocumentIngestionRequest:
        try:
            return DocumentIngestionRequest.model_validate(agent_input.data)
        except ValidationError as exc:
            raise ValidationException(
                f"Invalid input for '{AGENT_NAME}': {exc.errors(include_url=False)}",
                phase="input",
                agent=AGENT_NAME,
            ) from exc

    async def execute(
        self, payload: DocumentIngestionRequest, context: ExecutionContext
    ) -> dict[str, Any]:
        config = self._resolve_config(context)
        file_bytes = self._read_file(payload.file_path)

        if not file_bytes:
            raise AgentException(
                f"Uploaded file is empty: {payload.file_path}", agent=AGENT_NAME
            )

        filename = payload.filename or Path(payload.file_path).name
        doc_type = file_parsers.detect_document_type(
            filename, payload.mime_type or file_parsers.guess_mime_from_name(filename)
        )
        mime_type = file_parsers.canonical_mime(doc_type, payload.mime_type)

        if doc_type == DocumentType.UNKNOWN:
            raise AgentException(
                f"Unsupported or undetectable document type for '{filename}'.",
                agent=AGENT_NAME,
            )

        try:
            parsed = await asyncio.to_thread(
                file_parsers.parse, file_bytes, doc_type, ocr_text_threshold=config.ocr_text_threshold
            )
        except file_parsers.ParsingError as exc:
            raise AgentException(f"Failed to parse '{filename}': {exc}", agent=AGENT_NAME) from exc

        text = parsed.text
        ocr = OCRResult()
        if parsed.needs_ocr and config.ocr_enabled:
            ocr = await self._run_ocr(file_bytes, doc_type, mime_type, config, context)
            if ocr.text:
                text = (text + "\n" + ocr.text).strip() if text else ocr.text

        text = self._normalize_text(text)
        fingerprint = _fingerprint(file_bytes)
        document_id = payload.source_document_id or make_document_id(
            fingerprint, filename, length=config.id_hash_length
        )
        language = await self._detect_language(text, config, context)
        confidence = self._estimate_confidence(text, parsed.needs_ocr, ocr)

        metadata = DocumentMetadata(
            filename=filename,
            mime_type=mime_type,
            document_type=doc_type,
            page_count=parsed.page_count,
            word_count=len(text.split()),
            char_count=len(text),
            size_bytes=len(file_bytes),
            title=parsed.title,
            author=parsed.author,
            created_date=parsed.created_date,
            modified_date=parsed.modified_date,
            source_document_id=payload.source_document_id,
            project_id=payload.project_id,
            properties=parsed.properties,
        )

        chunks = chunk_text(
            text,
            document_id=document_id,
            strategy=ChunkStrategy(config.chunk_strategy),
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            id_hash_length=config.id_hash_length,
        )

        normalized = NormalizedDocument(
            text_content=text,
            language=language,
            extraction_confidence=confidence,
            ocr_applied=ocr.applied,
            fingerprint=fingerprint,
            metadata=metadata,
        )

        response = DocumentIngestionResponse(
            document_id=document_id,
            document_type=doc_type,
            mime_type=mime_type,
            language=normalized.language,
            text_content=normalized.text_content,
            metadata=normalized.metadata,
            chunks=chunks,
            ocr_applied=normalized.ocr_applied,
            extraction_confidence=normalized.extraction_confidence,
            fingerprint=normalized.fingerprint,
        )

        context.logger.info(
            "document_ingestion.ingested",
            extra={
                "event": "document_ingestion.ingested",
                "agent": AGENT_NAME,
                "correlation_id": context.correlation_id,
                "document_id": document_id,
                "document_type": doc_type.value,
                "ocr_applied": ocr.applied,
                "chars": len(text),
                "chunks": len(chunks),
                "language": language,
            },
        )
        return response.model_dump()

    async def validate_output(self, result: Any) -> dict[str, Any]:
        return DocumentIngestionResponse.model_validate(result).model_dump()

    # ----- internals ------------------------------------------------------- #

    @staticmethod
    def _resolve_config(context: ExecutionContext) -> DocumentIngestionConfig:
        overrides = context.extra.get(AGENT_NAME, {})
        return DocumentIngestionConfig(**overrides)

    @staticmethod
    def _read_file(file_path: str) -> bytes:
        try:
            return Path(file_path).read_bytes()
        except (FileNotFoundError, IsADirectoryError, PermissionError, OSError) as exc:
            raise AgentException(
                f"Could not read uploaded file '{file_path}': {exc}", agent=AGENT_NAME
            ) from exc

    @staticmethod
    def _resolve_ocr_engine(
        config: DocumentIngestionConfig, context: ExecutionContext
    ) -> OCREngine:
        injected = context.extra.get(OCR_ENGINE_KEY)
        if injected is not None:
            return injected
        azure = getattr(context.settings, "azure_openai", None)
        return build_ocr_engine(
            provider=config.ocr_provider,
            azure_endpoint=getattr(azure, "endpoint", None),
            azure_api_key=getattr(azure, "api_key", None),
        )

    async def _run_ocr(
        self,
        file_bytes: bytes,
        doc_type: DocumentType,
        mime_type: str,
        config: DocumentIngestionConfig,
        context: ExecutionContext,
    ) -> OCRResult:
        try:
            engine = self._resolve_ocr_engine(config, context)
            return await engine.run(file_bytes=file_bytes, doc_type=doc_type, mime_type=mime_type)
        except Exception as exc:  # noqa: BLE001 - OCR is best-effort, never fatal
            context.logger.warning(
                "document_ingestion.ocr_failed",
                extra={"event": "document_ingestion.ocr_failed", "agent": AGENT_NAME, "error": str(exc)},
            )
            return OCRResult(applied=False)

    async def _detect_language(
        self, text: str, config: DocumentIngestionConfig, context: ExecutionContext
    ) -> str:
        if config.language_detection == "off" or not text.strip():
            return "und"
        if config.language_detection == "llm":
            try:
                llm = context.services.llm
                data = await llm.json_complete(
                    system=_lang_prompt(),
                    prompt=text[:_LANG_EXCERPT_CHARS],
                    **config.llm_kwargs(),
                )
                lang = str(data.get("language", "")).strip().lower()
                if lang:
                    return lang
            except Exception as exc:  # noqa: BLE001 - fall back to heuristic
                context.logger.warning(
                    "document_ingestion.lang_llm_failed",
                    extra={"event": "document_ingestion.lang_llm_failed", "error": str(exc)},
                )
        return detect_language_heuristic(text)

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _estimate_confidence(text: str, needs_ocr: bool, ocr: OCRResult) -> float:
        if not text:
            return 0.0
        if ocr.applied:
            # Trust the OCR engine's own confidence.
            return round(ocr.confidence, 3)
        if needs_ocr:
            # Needed OCR but it didn't run/help — low confidence in completeness.
            return 0.3
        # Clean text-layer extraction; scale slightly by amount of text.
        return 0.95 if len(text) >= 64 else 0.8


__all__ = [
    "DocumentIngestionAgent",
    "AGENT_NAME",
    "make_document_id",
    "detect_language_heuristic",
]
