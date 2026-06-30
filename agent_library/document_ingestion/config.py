"""Per-agent configuration for the Document Ingestion Agent.

Overridable via ``AGENT_DOCUMENT_INGESTION_`` env vars. Each field maps 1:1 to a
``configuration_parameters`` metadata entry (asserted by a test).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DocumentIngestionConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENT_DOCUMENT_INGESTION_",
        extra="ignore",
    )

    ocr_enabled: bool = Field(
        default=True, description="Run OCR for scanned PDFs/images when needed."
    )
    ocr_provider: Literal["azure", "tesseract"] = Field(
        default="tesseract", description="OCR backend to use when OCR runs."
    )
    ocr_text_threshold: int = Field(
        default=32, ge=0,
        description="If extracted text is below this many chars, treat as scanned.",
    )
    chunk_strategy: Literal["fixed", "semantic", "graphrag"] = Field(
        default="fixed", description="Chunking strategy for the output chunks."
    )
    chunk_size: int = Field(default=1000, gt=0, description="Target chunk size (chars).")
    chunk_overlap: int = Field(default=100, ge=0, description="Overlap between fixed chunks (chars).")
    id_hash_length: int = Field(default=16, ge=8, le=40, description="Hex length of generated IDs.")
    language_detection: Literal["off", "heuristic", "llm"] = Field(
        default="heuristic", description="How to detect document language."
    )

    def llm_kwargs(self) -> dict[str, object]:
        return {"temperature": 0.0, "max_tokens": 64}


__all__ = ["DocumentIngestionConfig"]
