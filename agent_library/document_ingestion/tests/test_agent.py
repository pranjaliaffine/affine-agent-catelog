"""Tests for the Document Ingestion Agent.

Self-contained; real files are created in a temp dir and parsed with the actual
libraries. OCR uses an injected ``StubOCR`` (no Tesseract binary needed). Async
tests rely on ``asyncio_mode = "auto"``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_library import (
    AgentExecutor,
    AgentInput,
    AgentLoader,
    AgentRegistry,
    ExecutionContext,
    ExecutionStatus,
    Settings,
    WorkflowExecutor,
    WorkflowStatus,
    get_logger,
)
from agent_library.shared.container import ServiceContainer

from agent_library.document_ingestion import (
    AGENT_NAME,
    ChunkStrategy,
    DocumentIngestionAgent,
    StubOCR,
    chunk_text,
)
from agent_library.document_ingestion.ocr_service import OCR_ENGINE_KEY

PACKAGE_DIR = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
@pytest.fixture
def registry() -> AgentRegistry:
    reg = AgentRegistry()
    reg.register(DocumentIngestionAgent)
    return reg


def _context(ocr_text: str = "") -> ExecutionContext:
    ctx = ExecutionContext(
        services=ServiceContainer.for_testing(),
        settings=Settings(environment="test"),
        logger=get_logger("document_ingestion.test"),
    )
    ctx.extra[OCR_ENGINE_KEY] = StubOCR(text=ocr_text, confidence=0.85)
    return ctx


async def _run(reg, ctx, file_path, **data):
    agent = reg.create(AGENT_NAME, ctx)
    return await AgentExecutor(logger=ctx.logger).run(
        agent, AgentInput.of(file_path=str(file_path), **data), ctx
    )


def _make_pdf(path: Path, text: str) -> None:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def _make_docx(path: Path, paragraphs: list[str]) -> None:
    import docx

    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    d.save(str(path))


def _make_xlsx(path: Path) -> None:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["name", "amount"])
    ws.append(["Acme", 100])
    wb.save(str(path))


def _make_png(path: Path) -> None:
    from PIL import Image

    Image.new("RGB", (48, 48), (255, 255, 255)).save(str(path))


# --------------------------------------------------------------------------- #
# Ingestion by format
# --------------------------------------------------------------------------- #
async def test_txt_ingestion(registry, tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("Hello world. This is a plain text document for ingestion.")
    out = await _run(registry, _context(), f)
    assert out.ok and out.status is ExecutionStatus.SUCCESS
    assert out.data["document_type"] == "txt"
    assert "plain text document" in out.data["text_content"]
    assert out.data["ocr_applied"] is False
    assert out.data["fingerprint"].startswith("sha256:")
    assert out.data["document_id"].startswith("DOC_")
    assert out.data["metadata"]["char_count"] > 0


async def test_pdf_ingestion(registry, tmp_path):
    f = tmp_path / "doc.pdf"
    _make_pdf(f, "Acme Holdings Ltd incorporated in the Cayman Islands in 2014.")
    out = await _run(registry, _context(), f)
    assert out.ok
    assert out.data["document_type"] == "pdf"
    assert "Acme Holdings" in out.data["text_content"]
    assert out.data["ocr_applied"] is False  # has a real text layer


async def test_docx_ingestion(registry, tmp_path):
    f = tmp_path / "doc.docx"
    _make_docx(f, ["Quarterly compliance report.", "All checks passed."])
    out = await _run(registry, _context(), f)
    assert out.ok
    assert out.data["document_type"] == "docx"
    assert "Quarterly compliance report" in out.data["text_content"]


async def test_xlsx_ingestion(registry, tmp_path):
    f = tmp_path / "data.xlsx"
    _make_xlsx(f)
    out = await _run(registry, _context(), f)
    assert out.ok
    assert out.data["document_type"] == "xlsx"
    assert "Acme" in out.data["text_content"]


async def test_csv_ingestion(registry, tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("name,amount\nAcme,100\nBeta,200\n")
    out = await _run(registry, _context(), f)
    assert out.ok and out.data["document_type"] == "csv"
    assert "Acme" in out.data["text_content"]


async def test_image_ocr_ingestion(registry, tmp_path):
    f = tmp_path / "scan.png"
    _make_png(f)
    out = await _run(registry, _context(ocr_text="OCR EXTRACTED CONTENT"), f)
    assert out.ok
    assert out.data["document_type"] == "png"
    assert out.data["ocr_applied"] is True
    assert "OCR EXTRACTED CONTENT" in out.data["text_content"]


async def test_ocr_disabled_skips(registry, tmp_path):
    f = tmp_path / "scan.png"
    _make_png(f)
    ctx = _context(ocr_text="SHOULD NOT APPEAR")
    ctx.extra[AGENT_NAME] = {"ocr_enabled": False}
    out = await _run(registry, ctx, f)
    assert out.ok
    assert out.data["ocr_applied"] is False
    assert out.data["text_content"] == ""


# --------------------------------------------------------------------------- #
# Error handling
# --------------------------------------------------------------------------- #
async def test_malformed_file_fails(registry, tmp_path):
    f = tmp_path / "broken.pdf"
    f.write_bytes(b"%PDF-1.4 this is not a real pdf body \x00\x01")
    out = await _run(registry, _context(), f)
    assert not out.ok
    assert out.status is ExecutionStatus.FAILED
    assert out.error["error"] == "AgentException"


async def test_empty_file_fails(registry, tmp_path):
    f = tmp_path / "empty.txt"
    f.write_bytes(b"")
    out = await _run(registry, _context(), f)
    assert not out.ok
    assert out.error["error"] == "AgentException"


async def test_missing_file_fails(registry):
    out = await _run(registry, _context(), "/nonexistent/path/file.pdf")
    assert not out.ok
    assert out.error["error"] == "AgentException"


async def test_unsupported_type_fails(registry, tmp_path):
    f = tmp_path / "thing.bin"
    f.write_bytes(b"\x00\x01\x02\x03binarygibberish")
    out = await _run(registry, _context(), f)
    assert not out.ok
    assert out.error["error"] == "AgentException"


async def test_missing_file_path_fails_input(registry):
    ctx = _context()
    agent = registry.create(AGENT_NAME, ctx)
    out = await AgentExecutor(logger=ctx.logger).run(agent, AgentInput.of(filename="x.pdf"), ctx)
    assert not out.ok
    assert out.error["details"]["phase"] == "input"


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def test_fixed_chunking_overlaps_and_covers():
    text = "abcdefghij" * 30  # 300 chars
    chunks = chunk_text(text, document_id="DOC_x", strategy=ChunkStrategy.FIXED,
                        chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 3
    assert all(c.chunk_id.startswith("CHK_") for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].strategy is ChunkStrategy.FIXED


def test_semantic_and_graphrag_chunking():
    text = "# Intro\n\n" + ("Para one. " * 20) + "\n\n# Details\n\n" + ("Para two. " * 20)
    sem = chunk_text(text, document_id="DOC_y", strategy=ChunkStrategy.SEMANTIC, chunk_size=200)
    grag = chunk_text(text, document_id="DOC_y", strategy=ChunkStrategy.GRAPHRAG, chunk_size=200)
    assert sem and grag
    assert all(c.strategy is ChunkStrategy.SEMANTIC for c in sem)
    # GraphRAG attaches section metadata from headings.
    assert any(c.section for c in grag)


def test_chunk_ids_deterministic():
    a = chunk_text("hello world foo bar", document_id="DOC_z", chunk_size=8, chunk_overlap=2)
    b = chunk_text("hello world foo bar", document_id="DOC_z", chunk_size=8, chunk_overlap=2)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]


# --------------------------------------------------------------------------- #
# Metadata / contract / discovery / workflow
# --------------------------------------------------------------------------- #
def test_spec_json_matches_metadata():
    spec = json.loads((PACKAGE_DIR / "spec.json").read_text())
    assert spec == DocumentIngestionAgent.metadata.model_dump(mode="json")


def test_metadata_io_matches_models():
    from agent_library.document_ingestion.models import (
        DocumentIngestionRequest,
        DocumentIngestionResponse,
    )

    md = DocumentIngestionAgent.metadata
    assert {f.name for f in md.required_inputs} == set(DocumentIngestionRequest.model_fields)
    assert {f.name for f in md.produced_outputs} == set(DocumentIngestionResponse.model_fields)


def test_configuration_parameters_match_config_model():
    from agent_library.document_ingestion.config import DocumentIngestionConfig

    declared = {c.name for c in DocumentIngestionAgent.metadata.configuration_parameters}
    assert declared == set(DocumentIngestionConfig.model_fields)


def test_contract_json_matches_builder():
    disk = json.loads((PACKAGE_DIR / "contract.json").read_text())
    from agent_library.document_ingestion.contract import build_contract

    assert disk == build_contract().model_dump(mode="json")


def test_contract_workflow_position_and_enables():
    from agent_library.document_ingestion.contract import build_contract

    c = build_contract()
    assert c.workflow_position.can_start is True
    assert c.workflow_position.can_end is False
    assert c.workflow_position.preferred_stage == "ingestion"
    assert "entity_extraction" in c.enables
    assert "document.text" in c.produces and "document.normalized" in c.produces


def test_contract_enables_entity_extraction():
    """Document ingestion output feeds the entity extraction agent."""
    from agent_library.document_ingestion.contract import build_contract as ingestion
    from agent_library.entity_extraction.contract import build_contract as extraction

    assert extraction().can_follow([ingestion()])
    assert extraction().input_map_from([ingestion()]) == {"document_text": "text_content"}


def test_discovery_via_load_package():
    reg = AgentRegistry()
    loaded = AgentLoader(reg).load_package("agent_library.document_ingestion")
    assert AGENT_NAME in loaded and AGENT_NAME in reg


async def test_workflow_execution(registry, tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("Some ingestible content for the workflow test.")
    result = await WorkflowExecutor(registry).run(
        [AGENT_NAME], AgentInput.of(file_path=str(f)), _context()
    )
    assert result.ok and result.status is WorkflowStatus.SUCCESS
    assert "text_content" in result.state
    assert result.outputs[0].agent == AGENT_NAME
