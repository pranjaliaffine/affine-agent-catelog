"""Reusable text chunking service.

Three strategies, all deterministic:

* ``fixed`` — fixed-size character windows with overlap.
* ``semantic`` — pack paragraph/sentence boundaries up to a size budget so chunks
  don't split mid-thought.
* ``graphrag`` — semantic packing with larger windows and section/heading
  metadata, suited to GraphRAG indexing.

Chunk IDs are deterministic (``CHK_<sha1>``) so re-ingesting the same document
yields identical chunk identifiers.
"""

from __future__ import annotations

import hashlib
import re

from agent_library.document_ingestion.models import ChunkStrategy, DocumentChunk

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_HEADING = re.compile(r"^\s*(#{1,6}\s+.*|[A-Z][A-Z0-9 \-]{3,})\s*$")


def _token_estimate(text: str) -> int:
    # ~4 chars/token is a standard rough heuristic.
    return max(1, len(text) // 4)


def _chunk_id(document_id: str, index: int, text: str, *, length: int) -> str:
    digest = hashlib.sha1(f"{document_id}|{index}|{text}".encode("utf-8")).hexdigest()
    return f"CHK_{digest[:length]}"


def chunk_text(
    text: str,
    *,
    document_id: str,
    strategy: ChunkStrategy = ChunkStrategy.FIXED,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
    id_hash_length: int = 16,
) -> list[DocumentChunk]:
    """Split ``text`` into :class:`DocumentChunk`s per the chosen strategy."""
    text = text or ""
    if not text.strip():
        return []
    if strategy == ChunkStrategy.FIXED:
        spans = _fixed_spans(text, chunk_size, chunk_overlap)
    else:
        # semantic + graphrag share boundary packing; graphrag uses a larger window.
        budget = chunk_size if strategy == ChunkStrategy.SEMANTIC else max(chunk_size, 1500)
        spans = _semantic_spans(text, budget)

    chunks: list[DocumentChunk] = []
    for index, (start, end) in enumerate(spans):
        piece = text[start:end].strip()
        if not piece:
            continue
        chunks.append(
            DocumentChunk(
                chunk_id=_chunk_id(document_id, index, piece, length=id_hash_length),
                index=index,
                text=piece,
                char_count=len(piece),
                token_estimate=_token_estimate(piece),
                strategy=strategy,
                start_offset=start,
                end_offset=end,
                section=_section_for(text, start, end) if strategy == ChunkStrategy.GRAPHRAG else None,
            )
        )
    # Re-index after dropping any empties so indexes stay contiguous.
    for i, c in enumerate(chunks):
        c.index = i
    return chunks


def _fixed_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    size = max(1, size)
    overlap = max(0, min(overlap, size - 1))
    step = size - overlap
    spans: list[tuple[int, int]] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        spans.append((start, end))
        if end >= n:
            break
        start += step
    return spans


def _semantic_spans(text: str, budget: int) -> list[tuple[int, int]]:
    """Pack paragraphs (then sentences) up to ``budget`` chars without splitting."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    pending_start: int | None = None
    pending_len = 0

    for block in _iter_blocks(text):
        b_start, b_end = block
        b_len = b_end - b_start
        if pending_start is None:
            pending_start, pending_len = b_start, b_len
            continue
        if pending_len + b_len <= budget:
            pending_len = b_end - pending_start
        else:
            spans.append((pending_start, pending_start + pending_len))
            pending_start, pending_len = b_start, b_len
    if pending_start is not None:
        spans.append((pending_start, pending_start + pending_len))
    return spans or [(0, len(text))]


def _iter_blocks(text: str) -> list[tuple[int, int]]:
    """Yield (start, end) spans for paragraphs; fall back to the whole text."""
    blocks: list[tuple[int, int]] = []
    pos = 0
    for m in _PARAGRAPH_SPLIT.finditer(text):
        blocks.append((pos, m.start()))
        pos = m.end()
    blocks.append((pos, len(text)))
    return [(s, e) for s, e in blocks if e > s]


def _section_for(text: str, start: int, end: int) -> str | None:
    """Section label for a chunk: nearest preceding heading, else the first
    heading found inside the chunk itself."""
    preceding: str | None = None
    for line in text[:start].splitlines():
        if _HEADING.match(line):
            preceding = line.strip().lstrip("#").strip()
    if preceding:
        return preceding
    for line in text[start:end].splitlines():
        if _HEADING.match(line):
            return line.strip().lstrip("#").strip()
    return None


__all__ = ["chunk_text"]
