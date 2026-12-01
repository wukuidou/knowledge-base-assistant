"""Unit tests for multi-format loaders and structure-aware chunking."""

from __future__ import annotations

from pathlib import Path

from kb_assistant.chunking import chunk_documents, load_file


def test_load_and_chunk_markdown_preserves_section_heading(tmp_path: Path):
    md_file = tmp_path / "notes.md"
    body = "# 检索系统\n\n" + ("这是一段很长的中文技术说明，用于测试递归切分。" * 25)
    md_file.write_text(body, encoding="utf-8")

    docs = load_file(md_file)
    assert len(docs) == 1
    assert docs[0].metadata["type"] == "markdown"

    chunks = chunk_documents(docs, text_chunk_size=180, text_chunk_overlap=30)
    assert len(chunks) >= 3
    assert all(c.metadata.get("section") == "检索系统" for c in chunks)
    # Continuation chunks should retain heading context.
    assert all("检索系统" in c.text for c in chunks)


def test_load_html_strips_scripts_and_styles(tmp_path: Path):
    html_file = tmp_path / "page.html"
    html_file.write_text(
        "<html><head><style>.x{color:red}</style><script>alert(1)</script></head>"
        "<body><nav>Menu</nav><main><h1>RAG Guide</h1><p>Hybrid search works.</p></main></body></html>",
        encoding="utf-8",
    )

    docs = load_file(html_file)
    assert len(docs) == 1
    assert "alert(1)" not in docs[0].text
    assert "Menu" not in docs[0].text
    assert "Hybrid search works." in docs[0].text


def test_code_files_use_smaller_code_chunk_size(tmp_path: Path):
    py_file = tmp_path / "algo.py"
    py_file.write_text("\n".join(f"def fn_{i}(x):\n    return x + {i}\n" for i in range(20)), encoding="utf-8")

    docs = load_file(py_file)
    assert docs[0].metadata["type"] == "code"
    assert docs[0].metadata["language"] == "py"

    chunks = chunk_documents(docs, text_chunk_size=500, code_chunk_size=140, code_chunk_overlap=20)
    assert len(chunks) >= 4
    assert all(len(c.text) <= 140 for c in chunks)
