"""FastAPI HTTP & SSE server with integrated web UI and background document indexing."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from kb_assistant import __version__
from kb_assistant.agent import AssistantEngine
from kb_assistant.chunking import SUPPORTED_EXTENSIONS
from kb_assistant.config import Settings, get_settings
from kb_assistant.store import KnowledgeStore


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=10000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    mode: Literal["agent", "rag"] = "agent"
    retrieval_mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class SourceItem(BaseModel):
    doc_id: str
    file_name: str
    score: float
    excerpt: str
    bm25_rank: int | None = None
    dense_rank: int | None = None
    section: str | None = None


class ToolTraceItem(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    observation: str


class AskResponse(BaseModel):
    question: str
    answer: str
    mode: str
    sources: list[SourceItem] = Field(default_factory=list)
    tool_calls: list[ToolTraceItem] = Field(default_factory=list)


class FileInfo(BaseModel):
    name: str
    size: int
    type: str


class UploadResponse(BaseModel):
    success: list[FileInfo] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def _format_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _resolve_web_index() -> Path:
    return Path(__file__).resolve().parent.parent / "web" / "index.html"


def create_app(
    *,
    settings: Settings | None = None,
    store: KnowledgeStore | None = None,
    engine: AssistantEngine | None = None,
) -> FastAPI:
    """Application factory supporting dependency injection for tests."""
    cfg = settings or (store.settings if store is not None else get_settings())
    kb_store = store or KnowledgeStore(settings=cfg)
    kb_engine = engine or AssistantEngine(store=kb_store, settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        kb_store.close()

    app = FastAPI(
        title="Knowledge Base AI Assistant",
        version=__version__,
        lifespan=lifespan,
    )

    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    def serve_web_ui():
        index_html = _resolve_web_index()
        if index_html.exists():
            return FileResponse(index_html)
        return JSONResponse({"service": "Knowledge Base AI Assistant", "version": __version__})

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "chunks": kb_store.chunk_count(),
            "bm25_docs": kb_store.bm25_index.size,
            "sessions": kb_store.sessions.count(),
            "reranker_enabled": kb_store.retriever.reranker is not None,
        }

    @app.delete("/session/{session_id}")
    def clear_session(session_id: str) -> dict[str, str]:
        kb_store.sessions.clear(session_id)
        return {"status": "cleared", "session_id": session_id}

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        try:
            result = kb_engine.ask(
                payload.question,
                session_id=payload.session_id,
                mode=payload.mode,
                retrieval_mode=payload.retrieval_mode,
                top_k=payload.top_k,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return AskResponse(
            question=result.question,
            answer=result.answer,
            mode=result.mode,
            sources=[SourceItem(**s.to_dict()) for s in result.sources],
            tool_calls=[
                ToolTraceItem(
                    tool=t.tool, arguments=t.arguments, observation=t.observation
                )
                for t in result.tool_calls
            ],
        )

    @app.post("/ask/stream")
    def ask_stream(payload: AskRequest) -> StreamingResponse:
        def event_generator():
            try:
                for ev in kb_engine.stream_answer(
                    payload.question,
                    session_id=payload.session_id,
                    mode=payload.mode,
                    retrieval_mode=payload.retrieval_mode,
                    top_k=payload.top_k,
                ):
                    yield _format_sse(ev["event"], ev["data"])
            except Exception as exc:
                yield _format_sse("error", {"message": str(exc)})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    def _index_files_background(filepaths: list[Path]) -> None:
        for path in filepaths:
            try:
                kb_store.ingest_file(path)
            except Exception:
                # Status is recorded inside KnowledgeStore.ingest_file.
                continue

    @app.post("/upload", response_model=UploadResponse)
    async def upload_files(
        background_tasks: BackgroundTasks,
        files: list[UploadFile] = File(...),
    ) -> UploadResponse:
        if not files:
            raise HTTPException(status_code=400, detail="At least one file is required.")
        if len(files) > cfg.max_upload_files:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum {cfg.max_upload_files} files per upload.",
            )

        response = UploadResponse()
        saved_paths: list[Path] = []
        cfg.data_dir.mkdir(parents=True, exist_ok=True)

        for upload in files:
            if not upload.filename:
                response.errors.append("(unknown): empty filename")
                continue

            safe_name = Path(upload.filename).name
            if safe_name in {"", ".", ".."}:
                response.errors.append(f"{upload.filename}: invalid filename")
                continue

            ext = Path(safe_name).suffix.lower()
            if ext and ext not in SUPPORTED_EXTENSIONS:
                response.errors.append(f"{safe_name}: unsupported file extension '{ext}'")
                continue

            content = await upload.read()
            if not content:
                response.errors.append(f"{safe_name}: empty file")
                continue
            if len(content) > cfg.max_upload_bytes:
                response.errors.append(f"{safe_name}: exceeds size limit")
                continue

            dest = cfg.data_dir / safe_name
            if dest.exists():
                stem, suffix = dest.stem, dest.suffix
                idx = 1
                while dest.exists():
                    dest = cfg.data_dir / f"{stem}_{idx}{suffix}"
                    idx += 1

            dest.write_bytes(content)
            saved_paths.append(dest)
            kb_store.set_status(dest.name, "pending")
            response.success.append(
                FileInfo(
                    name=dest.name,
                    size=len(content),
                    type=dest.suffix.lower() or "text",
                )
            )

        if saved_paths:
            background_tasks.add_task(_index_files_background, saved_paths)
        return response

    @app.get("/upload/status")
    def upload_status() -> dict[str, str]:
        return kb_store.get_statuses()

    @app.get("/documents")
    def list_documents() -> dict[str, Any]:
        docs = kb_store.list_documents()
        return {"files": docs, "total": len(docs)}

    @app.delete("/documents/{filename:path}")
    def delete_document(filename: str) -> dict[str, Any]:
        try:
            removed = kb_store.delete_document(filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"File not found: {exc}") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "status": "deleted",
            "filename": filename,
            "chunks_removed": removed,
        }

    return app


def get_default_app() -> FastAPI:
    return create_app()
