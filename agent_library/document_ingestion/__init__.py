"""Document Ingestion Agent package."""

from __future__ import annotations

from agent_library.document_ingestion.agent import (
    AGENT_NAME,
    DocumentIngestionAgent,
    detect_language_heuristic,
    make_document_id,
)
from agent_library.document_ingestion.chunking import chunk_text
from agent_library.document_ingestion.config import DocumentIngestionConfig
from agent_library.document_ingestion.contract import (
    AgentContract,
    ContractField,
    WorkflowPosition,
    build_contract,
)
from agent_library.document_ingestion.models import (
    ChunkStrategy,
    DocumentChunk,
    DocumentIngestionRequest,
    DocumentIngestionResponse,
    DocumentMetadata,
    DocumentType,
    NormalizedDocument,
    OCRResult,
)
from agent_library.document_ingestion.ocr_service import (
    AzureDocumentIntelligenceOCR,
    OCREngine,
    StubOCR,
    TesseractOCR,
    build_ocr_engine,
)

__all__ = [
    "DocumentIngestionAgent",
    "AGENT_NAME",
    "DocumentIngestionConfig",
    "DocumentType",
    "ChunkStrategy",
    "DocumentMetadata",
    "DocumentChunk",
    "OCRResult",
    "NormalizedDocument",
    "DocumentIngestionRequest",
    "DocumentIngestionResponse",
    "OCREngine",
    "StubOCR",
    "AzureDocumentIntelligenceOCR",
    "TesseractOCR",
    "build_ocr_engine",
    "chunk_text",
    "make_document_id",
    "detect_language_heuristic",
    "AgentContract",
    "ContractField",
    "WorkflowPosition",
    "build_contract",
]
