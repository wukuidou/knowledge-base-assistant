"""Multi-format document loader and structure-aware chunker."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".c", ".h", ".hpp",
        ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".scala", ".sql", ".sh",
        ".bash", ".css", ".json", ".yaml", ".yml", ".toml",
    }
)

SUPPORTED_EXTENSIONS: frozenset[str] = (
    CODE_EXTENSIONS | {".pdf", ".docx", ".html", ".htm", ".md", ".txt"}
)


@dataclass
class RawDocument:
    """Normalized document extracted from a file on disk."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TextChunk:
    """Single indexed unit with deterministic chunk_id and provenance metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def load_file(filepath: Path) -> list[RawDocument]:
    """Load a supported document file into one or more RawDocuments."""
    resolved = filepath.resolve()
    ext = resolved.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(resolved)
    if ext == ".docx":
        return _load_docx(resolved)
    if ext in {".html", ".htm"}:
        return _load_html(resolved)
    if ext == ".md":
        return _load_markdown(resolved)
    if ext in CODE_EXTENSIONS:
        return _load_code(resolved)
    return _load_text(resolved)


def _load_pdf(filepath: Path) -> list[RawDocument]:
    import pymupdf  # Lazy import so lightweight tooling stays fast

    docs: list[RawDocument] = []
    with pymupdf.open(str(filepath)) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                docs.append(
                    RawDocument(
                        text=text,
                        metadata={
                            "file_name": filepath.name,
                            "source": str(filepath),
                            "type": "pdf",
                            "page": page_num,
                        },
                    )
                )
    return docs


def _load_docx(filepath: Path) -> list[RawDocument]:
    from docx import Document as DocxDocument

    doc = DocxDocument(str(filepath))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            parts.append("\n".join(rows))
    text = "\n\n".join(parts).strip()
    if not text:
        return []
    return [
        RawDocument(
            text=text,
            metadata={
                "file_name": filepath.name,
                "source": str(filepath),
                "type": "docx",
            },
        )
    ]


def _load_html(filepath: Path) -> list[RawDocument]:
    from bs4 import BeautifulSoup

    raw = filepath.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()]
    text = "\n\n".join(lines).strip()
    if not text:
        return []
    return [
        RawDocument(
            text=text,
            metadata={
                "file_name": filepath.name,
                "source": str(filepath),
                "type": "html",
            },
        )
    ]


def _load_markdown(filepath: Path) -> list[RawDocument]:
    text = filepath.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [
        RawDocument(
            text=text,
            metadata={
                "file_name": filepath.name,
                "source": str(filepath),
                "type": "markdown",
            },
        )
    ]


def _load_code(filepath: Path) -> list[RawDocument]:
    text = filepath.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [
        RawDocument(
            text=text,
            metadata={
                "file_name": filepath.name,
                "source": str(filepath),
                "type": "code",
                "language": filepath.suffix.lstrip("."),
            },
        )
    ]


def _load_text(filepath: Path) -> list[RawDocument]:
    text = filepath.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [
        RawDocument(
            text=text,
            metadata={
                "file_name": filepath.name,
                "source": str(filepath),
                "type": "text",
            },
        )
    ]


# ---- Recursive / structure-aware chunking ----

_MD_HEADING_RE = re.compile(r"(?m)^(?=#{1,4}\s+)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?;；\n])\s*")


def _split_text_recursive(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: tuple[str, ...],
) -> list[str]:
    """Split text while preserving semantic boundaries as much as possible."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    if not separators:
        step = max(1, chunk_size - chunk_overlap)
        return [
            cleaned[i : i + chunk_size].strip()
            for i in range(0, len(cleaned), step)
            if cleaned[i : i + chunk_size].strip()
        ]

    sep = separators[0]
    rest = separators[1:]
    if sep == "__SENTENCE__":
        pieces = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
        joiner = " "
    else:
        pieces = [p.strip() for p in cleaned.split(sep) if p.strip()]
        joiner = sep

    if len(pieces) <= 1:
        return _split_text_recursive(cleaned, chunk_size, chunk_overlap, rest)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(piece) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_text_recursive(piece, chunk_size, chunk_overlap, rest))
            continue

        candidate = f"{current}{joiner}{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                overlap_tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                candidate_with_overlap = (
                    f"{overlap_tail}{joiner}{piece}" if overlap_tail else piece
                )
                current = (
                    candidate_with_overlap
                    if len(candidate_with_overlap) <= chunk_size
                    else piece
                )
            else:
                current = piece

    if current:
        chunks.append(current)
    return chunks


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (section_heading, section_body) tuples."""
    sections = [s.strip() for s in _MD_HEADING_RE.split(text) if s.strip()]
    parsed: list[tuple[str, str]] = []
    for sec in sections:
        first_line = sec.splitlines()[0].strip()
        heading = first_line.lstrip("#").strip() if first_line.startswith("#") else ""
        parsed.append((heading, sec))
    return parsed or [("", text)]


def _make_chunk_id(source: str, index: int, text: str) -> str:
    digest = hashlib.sha1(f"{source}::{index}::{text[:120]}".encode("utf-8")).hexdigest()[:12]
    return f"chunk-{index:04d}-{digest}"


def chunk_documents(
    documents: list[RawDocument],
    *,
    text_chunk_size: int = 500,
    text_chunk_overlap: int = 60,
    code_chunk_size: int = 320,
    code_chunk_overlap: int = 40,
) -> list[TextChunk]:
    """Chunk documents with format-aware strategies and deterministic IDs."""
    chunks: list[TextChunk] = []
    chunk_counter = 0

    for doc in documents:
        doc_type = doc.metadata.get("type", "text")
        source = str(doc.metadata.get("source", doc.metadata.get("file_name", "unknown")))

        if doc_type == "code":
            pieces = _split_text_recursive(
                doc.text,
                chunk_size=code_chunk_size,
                chunk_overlap=code_chunk_overlap,
                separators=("\n\n", "\n"),
            )
            for piece in pieces:
                meta = dict(doc.metadata)
                meta["chunk_index"] = chunk_counter
                chunks.append(
                    TextChunk(
                        chunk_id=_make_chunk_id(source, chunk_counter, piece),
                        text=piece,
                        metadata=meta,
                    )
                )
                chunk_counter += 1
        elif doc_type == "markdown":
            for heading, section_text in _split_markdown_sections(doc.text):
                pieces = _split_text_recursive(
                    section_text,
                    chunk_size=text_chunk_size,
                    chunk_overlap=text_chunk_overlap,
                    separators=("\n\n", "\n", "__SENTENCE__"),
                )
                for piece in pieces:
                    # Keep heading context when a long section spans multiple chunks.
                    contextualized = (
                        f"## {heading}\n{piece}"
                        if heading and not piece.lstrip().startswith("#")
                        else piece
                    )
                    meta = dict(doc.metadata)
                    meta["chunk_index"] = chunk_counter
                    if heading:
                        meta["section"] = heading
                    chunks.append(
                        TextChunk(
                            chunk_id=_make_chunk_id(source, chunk_counter, contextualized),
                            text=contextualized,
                            metadata=meta,
                        )
                    )
                    chunk_counter += 1
        else:
            pieces = _split_text_recursive(
                doc.text,
                chunk_size=text_chunk_size,
                chunk_overlap=text_chunk_overlap,
                separators=("\n\n", "\n", "__SENTENCE__"),
            )
            for piece in pieces:
                meta = dict(doc.metadata)
                meta["chunk_index"] = chunk_counter
                chunks.append(
                    TextChunk(
                        chunk_id=_make_chunk_id(source, chunk_counter, piece),
                        text=piece,
                        metadata=meta,
                    )
                )
                chunk_counter += 1

    return chunks
