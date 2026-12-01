"""End-to-end FastAPI endpoint tests (sync, SSE streaming, upload, delete, security)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from kb_assistant.agent import AssistantEngine
from kb_assistant.api import create_app
from kb_assistant.config import Settings
from kb_assistant.store import HashEmbeddingProvider, KnowledgeStore


class _StreamFakeLLM:
    def __init__(self, reply: str = "Mock RAG answer based on retrieved context."):
        self.reply = reply
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        if kwargs.get("stream"):
            return [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=self.reply[:12]))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=self.reply[12:]))]),
            ]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply, tool_calls=[]))]
        )


def _build_test_client(tmp_path: Path) -> TestClient:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "intro.md").write_text(
        "# FastAPI Lifespan\n\nFastAPI 推荐使用 lifespan 上下文管理器替代 on_event。",
        encoding="utf-8",
    )
    settings = Settings(
        llm_api_key="test-key",
        embedding_backend="hash",
        data_dir=data_dir,
        storage_dir=tmp_path / "chroma",
    )
    store = KnowledgeStore(settings=settings, embedding_provider=HashEmbeddingProvider())
    store.ingest_directory()
    engine = AssistantEngine(store=store, settings=settings, llm_client=_StreamFakeLLM())
    app = create_app(settings=settings, store=store, engine=engine)
    return TestClient(app)


def test_health_and_web_root(tmp_path: Path):
    with _build_test_client(tmp_path) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200

        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["chunks"] >= 1
        assert body["bm25_docs"] == body["chunks"]


def test_ask_and_sse_stream_endpoints(tmp_path: Path):
    with _build_test_client(tmp_path) as client:
        r_ask = client.post(
            "/ask",
            json={"question": "lifespan 替代了什么？", "session_id": "t1", "mode": "rag"},
        )
        assert r_ask.status_code == 200
        data = r_ask.json()
        assert "Mock RAG answer" in data["answer"]
        assert len(data["sources"]) >= 1
        assert data["sources"][0]["file_name"] == "intro.md"

        r_stream = client.post(
            "/ask/stream",
            json={"question": "再解释一下", "session_id": "t1", "mode": "rag"},
        )
        assert r_stream.status_code == 200
        assert "text/event-stream" in r_stream.headers["content-type"]
        assert "event: sources" in r_stream.text
        assert "event: delta" in r_stream.text
        assert "event: done" in r_stream.text

        r_clear = client.delete("/session/t1")
        assert r_clear.status_code == 200


def test_upload_list_delete_and_path_traversal_guard(tmp_path: Path):
    with _build_test_client(tmp_path) as client:
        # Upload valid markdown document
        r_up = client.post(
            "/upload",
            files={"files": ("new_note.md", b"# BM25\nBM25 uses IDF weighting.", "text/markdown")},
        )
        assert r_up.status_code == 200
        assert len(r_up.json()["success"]) == 1

        # Reject unsupported binary extension
        r_bad = client.post(
            "/upload",
            files={"files": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        assert r_bad.status_code == 200
        assert len(r_bad.json()["errors"]) == 1

        # Document appears in listing
        r_docs = client.get("/documents")
        names = [f["name"] for f in r_docs.json()["files"]]
        assert "new_note.md" in names

        # Delete removes file and chunks cleanly
        r_del = client.delete("/documents/new_note.md")
        assert r_del.status_code == 200
        assert r_del.json()["chunks_removed"] >= 1

        # Path traversal attempt must be rejected
        r_trav = client.delete("/documents/..%2Fsecret.txt")
        assert r_trav.status_code in (400, 404)
