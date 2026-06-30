"""Typed models for the Document Ingestion Agent.

Single source of truth for the agent's contract. Strict Pydantic v2 throughout;
no generic ``dict[str, Any]`` — parser-specific extras live in a typed
``properties: dict[str, str]`` map.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DocumentType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    CSV = "csv"
    XLSX = "xlsx"
    PNG = "png"
    JPG = "jpg"
    JPEG = "jpeg"
    UNKNOWN = "unknown"


class ChunkStrategy(StrEnum):
    FIXED = "fixed"
    SEMANTIC = "semantic"
    GRAPHRAG = "graphrag"


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
class DocumentIngestionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    file_path: str = Field(..., min_length=1, description="Path to the uploaded file.")
    filename: str | None = Field(default=None, description="Original filename.")
    source_document_id: str | None = Field(
        default=None, description="Caller-supplied document identifier, if any."
    )
    project_id: str | None = Field(default=None, description="Owning project/workspace.")
    mime_type: str | None = Field(default=None, description="MIME type, if known.")


# --------------------------------------------------------------------------- #
# Output building blocks
# --------------------------------------------------------------------------- #
class DocumentMetadata(BaseModel):
    """Document-level metadata. ``properties`` holds typed parser-specific extras."""

    model_config = ConfigDict(extra="forbid")

    filename: str | None = None
    mime_type: str | None = None
    document_type: DocumentType = DocumentType.UNKNOWN
    page_count: int | None = Field(default=None, ge=0)
    word_count: int = Field(default=0, ge=0)
    char_count: int = Field(default=0, ge=0)
    size_bytes: int | None = Field(default=None, ge=0)
    title: str | None = None
    author: str | None = None
    created_date: str | None = None
    modified_date: str | None = None
    source_document_id: str | None = None
    project_id: str | None = None
    properties: dict[str, str] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    index: int = Field(..., ge=0)
    text: str
    char_count: int = Field(..., ge=0)
    token_estimate: int = Field(..., ge=0)
    strategy: ChunkStrategy
    start_offset: int = Field(..., ge=0)
    end_offset: int = Field(..., ge=0)
    section: str | None = None


class OCRResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    applied: bool = False
    provider: str | None = None
    text: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    pages_processed: int = Field(default=0, ge=0)


class NormalizedDocument(BaseModel):
    """Output of the normalization step (text + metadata + detection)."""

    model_config = ConfigDict(extra="forbid")

    text_content: str = ""
    language: str = "und"
    extraction_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    ocr_applied: bool = False
    fingerprint: str = ""
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)


# --------------------------------------------------------------------------- #
# Response contract
# --------------------------------------------------------------------------- #
class DocumentIngestionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = ""
    document_type: DocumentType = DocumentType.UNKNOWN
    mime_type: str = ""
    language: str = "und"
    text_content: str = ""
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    chunks: list[DocumentChunk] = Field(default_factory=list)
    ocr_applied: bool = False
    extraction_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    fingerprint: str = ""


__all__ = [
    "DocumentType",
    "ChunkStrategy",
    "DocumentIngestionRequest",
    "DocumentMetadata",
    "DocumentChunk",
    "OCRResult",
    "NormalizedDocument",
    "DocumentIngestionResponse",
]
