"""OCR abstraction layer.

Agents depend on the :class:`OCREngine` protocol, never on a specific OCR SDK
(mirrors the framework's LLM-client pattern). Implementations:

* :class:`AzureDocumentIntelligenceOCR` — cloud OCR (lazy-imports the Azure SDK).
* :class:`TesseractOCR` — local fallback (lazy-imports pytesseract/Pillow/PyMuPDF).
* :class:`StubOCR` — deterministic, dependency-free, for tests/offline.

OCR is optional and configurable; the factory selects an engine from config, and
a pre-built engine can be injected via ``context.extra`` for testing.
"""

from __future__ import annotations

import asyncio
import io
from typing import Any, Protocol, runtime_checkable

from agent_library.document_ingestion.models import DocumentType, OCRResult

#: context.extra key under which a pre-built OCR engine may be injected.
OCR_ENGINE_KEY = "document_ingestion_ocr"


@runtime_checkable
class OCREngine(Protocol):
    """Provider-agnostic OCR interface."""

    name: str

    async def run(
        self, *, file_bytes: bytes, doc_type: DocumentType, mime_type: str
    ) -> OCRResult: ...


class StubOCR:
    """Deterministic in-memory OCR for tests and offline development."""

    name = "stub"

    def __init__(self, text: str = "", confidence: float = 0.9) -> None:
        self._text = text
        self._confidence = confidence
        self.calls: list[str] = []

    async def run(
        self, *, file_bytes: bytes, doc_type: DocumentType, mime_type: str
    ) -> OCRResult:
        self.calls.append(doc_type.value)
        return OCRResult(
            applied=True,
            provider=self.name,
            text=self._text,
            confidence=self._confidence if self._text else 0.0,
            pages_processed=1,
        )


class AzureDocumentIntelligenceOCR:
    """Azure AI Document Intelligence OCR (cloud)."""

    name = "azure_document_intelligence"

    def __init__(self, *, endpoint: str, api_key: str, model: str = "prebuilt-read") -> None:
        if not endpoint or not api_key:
            raise ValueError("Azure Document Intelligence requires endpoint and api_key.")
        self._endpoint = endpoint
        self._api_key = api_key
        self._model = model

    async def run(
        self, *, file_bytes: bytes, doc_type: DocumentType, mime_type: str
    ) -> OCRResult:
        try:
            from azure.ai.documentintelligence import DocumentIntelligenceClient
            from azure.core.credentials import AzureKeyCredential
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "azure-ai-documentintelligence is required for Azure OCR."
            ) from exc

        client = DocumentIntelligenceClient(
            endpoint=self._endpoint, credential=AzureKeyCredential(self._api_key)
        )

        def _analyze() -> Any:
            poller = client.begin_analyze_document(
                self._model,
                analyze_request=io.BytesIO(file_bytes),
                content_type="application/octet-stream",
            )
            return poller.result()

        result: Any = await asyncio.to_thread(_analyze)
        text = result.content or ""
        pages = len(getattr(result, "pages", []) or [])
        return OCRResult(
            applied=True,
            provider=self.name,
            text=text.strip(),
            confidence=0.9 if text else 0.0,
            pages_processed=pages or 1,
        )


class TesseractOCR:
    """Local Tesseract OCR fallback. Rasterises PDFs via PyMuPDF."""

    name = "tesseract"

    def __init__(self, *, lang: str = "eng", dpi: int = 200) -> None:
        self._lang = lang
        self._dpi = dpi

    async def run(
        self, *, file_bytes: bytes, doc_type: DocumentType, mime_type: str
    ) -> OCRResult:
        try:
            import pytesseract
            from PIL import Image  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("pytesseract and Pillow are required for Tesseract OCR.") from exc

        def _recognize() -> tuple[str, int]:
            images = self._to_images(file_bytes, doc_type)
            texts = [pytesseract.image_to_string(img, lang=self._lang) for img in images]
            joined = "\n".join(t.strip() for t in texts if t.strip()).strip()
            return joined, len(images)

        text, page_count = await asyncio.to_thread(_recognize)
        return OCRResult(
            applied=True,
            provider=self.name,
            text=text,
            confidence=0.6 if text else 0.0,  # heuristic; Tesseract gives noisier output
            pages_processed=page_count,
        )

    def _to_images(self, file_bytes: bytes, doc_type: DocumentType) -> list[Any]:
        from PIL import Image

        if doc_type == DocumentType.PDF:
            import fitz

            doc = fitz.open(stream=file_bytes, filetype="pdf")
            images = []
            try:
                for page in doc:
                    pix = page.get_pixmap(dpi=self._dpi)
                    images.append(Image.open(io.BytesIO(pix.tobytes("png"))))
            finally:
                doc.close()
            return images
        return [Image.open(io.BytesIO(file_bytes))]


def build_ocr_engine(
    *,
    provider: str,
    azure_endpoint: str | None = None,
    azure_api_key: str | None = None,
) -> OCREngine:
    """Construct an OCR engine from configuration."""
    if provider == "azure":
        return AzureDocumentIntelligenceOCR(
            endpoint=azure_endpoint or "", api_key=azure_api_key or ""
        )
    if provider == "tesseract":
        return TesseractOCR()
    raise ValueError(f"Unknown OCR provider: {provider!r}")


__all__ = [
    "OCREngine",
    "OCR_ENGINE_KEY",
    "StubOCR",
    "AzureDocumentIntelligenceOCR",
    "TesseractOCR",
    "build_ocr_engine",
]
