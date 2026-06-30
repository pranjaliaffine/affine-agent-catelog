"""File type detection and text/metadata extraction.

Heavy parsing libraries (PyMuPDF, python-docx, openpyxl/pandas, Pillow) are
lazy-imported so the package imports cleanly without them; a missing dependency
raises a clear :class:`ParsingError` only when that format is actually parsed.

Each parser returns a :class:`ParseResult`: the extracted text, a typed metadata
patch, page count, and whether OCR is needed (e.g. a scanned PDF or an image).
"""

from __future__ import annotations

import csv
import io
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path

from agent_library.document_ingestion.models import DocumentType

# Extension → type and a canonical MIME map (deterministic, no I/O).
_EXT_TO_TYPE: dict[str, DocumentType] = {
    ".pdf": DocumentType.PDF,
    ".docx": DocumentType.DOCX,
    ".txt": DocumentType.TXT,
    ".text": DocumentType.TXT,
    ".md": DocumentType.TXT,
    ".csv": DocumentType.CSV,
    ".xlsx": DocumentType.XLSX,
    ".xlsm": DocumentType.XLSX,
    ".png": DocumentType.PNG,
    ".jpg": DocumentType.JPG,
    ".jpeg": DocumentType.JPEG,
}

_MIME_TO_TYPE: dict[str, DocumentType] = {
    "application/pdf": DocumentType.PDF,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": DocumentType.DOCX,
    "text/plain": DocumentType.TXT,
    "text/csv": DocumentType.CSV,
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": DocumentType.XLSX,
    "image/png": DocumentType.PNG,
    "image/jpeg": DocumentType.JPEG,
}

_CANONICAL_MIME: dict[DocumentType, str] = {
    DocumentType.PDF: "application/pdf",
    DocumentType.DOCX: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    DocumentType.TXT: "text/plain",
    DocumentType.CSV: "text/csv",
    DocumentType.XLSX: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    DocumentType.PNG: "image/png",
    DocumentType.JPG: "image/jpeg",
    DocumentType.JPEG: "image/jpeg",
    DocumentType.UNKNOWN: "application/octet-stream",
}

_IMAGE_TYPES = {DocumentType.PNG, DocumentType.JPG, DocumentType.JPEG}


class ParsingError(Exception):
    """Raised when a file cannot be parsed (missing dependency or malformed file)."""


@dataclass
class ParseResult:
    text: str = ""
    page_count: int | None = None
    needs_ocr: bool = False
    properties: dict[str, str] = field(default_factory=dict)
    title: str | None = None
    author: str | None = None
    created_date: str | None = None
    modified_date: str | None = None


def detect_document_type(
    filename: str | None, mime_type: str | None
) -> DocumentType:
    """Detect type from MIME first (if recognised), else file extension."""
    if mime_type:
        mapped = _MIME_TO_TYPE.get(mime_type.split(";")[0].strip().lower())
        if mapped:
            return mapped
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in _EXT_TO_TYPE:
            return _EXT_TO_TYPE[ext]
    return DocumentType.UNKNOWN


def canonical_mime(doc_type: DocumentType, provided: str | None) -> str:
    if provided:
        return provided
    return _CANONICAL_MIME.get(doc_type, "application/octet-stream")


def guess_mime_from_name(filename: str | None) -> str | None:
    if not filename:
        return None
    guessed, _ = mimetypes.guess_type(filename)
    return guessed


# --------------------------------------------------------------------------- #
# Per-format parsers
# --------------------------------------------------------------------------- #
def parse(file_bytes: bytes, doc_type: DocumentType, *, ocr_text_threshold: int) -> ParseResult:
    """Dispatch to the right parser for ``doc_type``."""
    if doc_type == DocumentType.PDF:
        return _parse_pdf(file_bytes, ocr_text_threshold=ocr_text_threshold)
    if doc_type == DocumentType.DOCX:
        return _parse_docx(file_bytes)
    if doc_type == DocumentType.TXT:
        return _parse_txt(file_bytes)
    if doc_type == DocumentType.CSV:
        return _parse_csv(file_bytes)
    if doc_type == DocumentType.XLSX:
        return _parse_xlsx(file_bytes)
    if doc_type in _IMAGE_TYPES:
        # Images carry no extractable text; defer entirely to OCR.
        return ParseResult(text="", page_count=1, needs_ocr=True)
    raise ParsingError(f"Unsupported document type: {doc_type}")


def _parse_pdf(file_bytes: bytes, *, ocr_text_threshold: int) -> ParseResult:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - env dependent
        raise ParsingError("PyMuPDF (pymupdf) is required to parse PDFs.") from exc
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ParsingError(f"Could not open PDF: {exc}") from exc
    try:
        parts = [page.get_text("text") for page in doc]
        text = "\n".join(parts).strip()
        meta = doc.metadata or {}
        props = {k: str(v) for k, v in meta.items() if v}
        # A PDF with almost no extractable text is likely scanned → OCR.
        needs_ocr = len(text) < ocr_text_threshold
        return ParseResult(
            text=text,
            page_count=doc.page_count,
            needs_ocr=needs_ocr,
            properties=props,
            title=meta.get("title") or None,
            author=meta.get("author") or None,
            created_date=meta.get("creationDate") or None,
            modified_date=meta.get("modDate") or None,
        )
    finally:
        doc.close()


def _parse_docx(file_bytes: bytes) -> ParseResult:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover
        raise ParsingError("python-docx is required to parse DOCX files.") from exc
    try:
        document = docx.Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ParsingError(f"Could not open DOCX: {exc}") from exc
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    # Include table cell text too.
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))
    text = "\n".join(paragraphs).strip()
    cp = document.core_properties
    return ParseResult(
        text=text,
        page_count=None,
        needs_ocr=False,
        title=cp.title or None,
        author=cp.author or None,
        created_date=str(cp.created) if cp.created else None,
        modified_date=str(cp.modified) if cp.modified else None,
    )


def _parse_txt(file_bytes: bytes) -> ParseResult:
    text = file_bytes.decode("utf-8", errors="replace").strip()
    return ParseResult(text=text, page_count=None, needs_ocr=False)


def _parse_csv(file_bytes: bytes) -> ParseResult:
    decoded = file_bytes.decode("utf-8", errors="replace")
    try:
        rows = list(csv.reader(io.StringIO(decoded)))
    except Exception as exc:
        raise ParsingError(f"Could not parse CSV: {exc}") from exc
    text = "\n".join(", ".join(cell for cell in row) for row in rows).strip()
    props = {"row_count": str(len(rows)), "column_count": str(len(rows[0]) if rows else 0)}
    return ParseResult(text=text, page_count=None, needs_ocr=False, properties=props)


def _parse_xlsx(file_bytes: bytes) -> ParseResult:
    try:
        import openpyxl
    except ImportError as exc:  # pragma: no cover
        raise ParsingError("openpyxl is required to parse XLSX files.") from exc
    try:
        wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    except Exception as exc:
        raise ParsingError(f"Could not open XLSX: {exc}") from exc
    lines: list[str] = []
    sheet_names = wb.sheetnames
    for ws in wb.worksheets:
        lines.append(f"# Sheet: {ws.title}")
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None]
            if cells:
                lines.append(", ".join(cells))
    wb.close()
    text = "\n".join(lines).strip()
    props = {"sheet_count": str(len(sheet_names)), "sheets": ", ".join(sheet_names)}
    return ParseResult(text=text, page_count=len(sheet_names), needs_ocr=False, properties=props)


__all__ = [
    "ParsingError",
    "ParseResult",
    "detect_document_type",
    "canonical_mime",
    "guess_mime_from_name",
    "parse",
]
