"""Storage layer: pluggable embeddings, ChromaDB vector store, BM25 sync, and session TTL."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

from kb_assistant.chunking import TextChunk, chunk_documents, load_file
from kb_assistant.config import Settings, get_settings
from kb_assistant.retrieval import (
    BM25Index,
    CrossEncoderReranker,
    DenseRetrieverProtocol,
    HybridRetriever,
    IndexedDocument,
    RerankerProtocol,
    RetrievedChunk,
    tokenize_bilingual,
)


class EmbeddingProvider(Protocol):
    """Protocol for text embedding backends."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class HashEmbeddingProvider:
    """Deterministic lightweight n-gram hash embedding for offline tests & CI."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = tokenize_bilingual(text)
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class HuggingFaceEmbeddingProvider:
    """Local sentence-transformers embedding provider (lazy loaded)."""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, row)) for row in vectors]


class OpenAIEmbeddingProvider:
    """OpenAI-compatible remote embedding API provider."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embeddings.create(model=self.model, input=list(texts))
        return [list(item.embedding) for item in resp.data]


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    backend = settings.embedding_backend.strip().lower()
    if backend == "hash":
        return HashEmbeddingProvider()
    if backend == "openai":
        return OpenAIEmbeddingProvider(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
        )
    return HuggingFaceEmbeddingProvider(model_name=settings.embedding_model)


class ChromaDenseRetriever:
    """ChromaDB-backed dense retriever with explicit embeddings and cosine distance."""

    def __init__(
        self,
        storage_dir: Path,
        collection_name: str,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        import chromadb

        storage_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(storage_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = embedding_provider

    def count(self) -> int:
        return int(self._collection.count())

    def upsert_chunks(self, chunks: Sequence[TextChunk]) -> int:
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        embeddings = self._embedder.embed(texts)
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[_sanitize_metadata(c.metadata) for c in chunks],
        )
        return len(chunks)

    def get_all_documents(self) -> list[IndexedDocument]:
        if self._collection.count() == 0:
            return []
        data = self._collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or [{} for _ in ids]
        return [
            IndexedDocument(doc_id=doc_id, text=text, metadata=meta or {})
            for doc_id, text, meta in zip(ids, docs, metas)
            if text
        ]

    def delete_by_file_name(self, file_name: str) -> list[str]:
        if self._collection.count() == 0:
            return []
        matched_ids: list[str] = []
        try:
            res = self._collection.get(where={"file_name": file_name}, include=[])
            matched_ids = list(res.get("ids") or [])
        except Exception:
            data = self._collection.get(include=["metadatas"])
            for doc_id, meta in zip(data.get("ids") or [], data.get("metadatas") or []):
                if meta and meta.get("file_name") == file_name:
                    matched_ids.append(doc_id)
        if matched_ids:
            self._collection.delete(ids=matched_ids)
        return matched_ids

    def search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        total = self._collection.count()
        if total == 0 or top_k <= 0:
            return []
        q_emb = self._embedder.embed([query])[0]
        res = self._collection.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for rank, (doc_id, text, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            # Convert cosine distance (0 = identical) into similarity score.
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    doc_id=doc_id,
                    text=text,
                    score=similarity,
                    metadata=meta or {},
                    dense_rank=rank,
                )
            )
        return results

    def close(self) -> None:
        try:
            if hasattr(self._client, "close"):
                self._client.close()
        except Exception:
            pass


def _sanitize_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    clean: dict[str, str | int | float | bool] = {}
    for key, value in meta.items():
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        elif value is not None:
            clean[key] = str(value)
    return clean


class SessionManager:
    """Thread-safe in-memory conversation history store with TTL eviction."""

    def __init__(self, ttl_seconds: int = 3600, max_messages: int = 10) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_messages = max_messages
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [
            sid
            for sid, data in self._sessions.items()
            if now - data["last_access"] > self.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        with self._lock:
            self._evict_expired()
            entry = self._sessions.setdefault(
                session_id, {"history": [], "last_access": time.time()}
            )
            entry["last_access"] = time.time()
            return list(entry["history"])

    def append_turn(self, session_id: str, user_msg: str, assistant_msg: str) -> None:
        with self._lock:
            self._evict_expired()
            entry = self._sessions.setdefault(
                session_id, {"history": [], "last_access": time.time()}
            )
            entry["history"].append({"role": "user", "content": user_msg})
            entry["history"].append(
                {"role": "assistant", "content": assistant_msg or "(empty response)"}
            )
            if len(entry["history"]) > self.max_messages:
                entry["history"] = entry["history"][-self.max_messages :]
            entry["last_access"] = time.time()

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def count(self) -> int:
        with self._lock:
            self._evict_expired()
            return len(self._sessions)


class KnowledgeStore:
    """Unified facade synchronizing disk documents, ChromaDB vectors, and BM25 index."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        dense_retriever: DenseRetrieverProtocol | None = None,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._status_lock = threading.Lock()
        self._processing_status: dict[str, str] = {}

        if dense_retriever is None:
            embedder = embedding_provider or create_embedding_provider(self.settings)
            self._chroma: ChromaDenseRetriever | None = ChromaDenseRetriever(
                storage_dir=self.settings.storage_dir,
                collection_name=self.settings.collection_name,
                embedding_provider=embedder,
            )
            dense_backend: DenseRetrieverProtocol = self._chroma
        else:
            self._chroma = None
            dense_backend = dense_retriever

        if reranker is None and self.settings.rerank_model:
            reranker = CrossEncoderReranker(self.settings.rerank_model)

        self.bm25_index = BM25Index()
        self.retriever = HybridRetriever(
            bm25_index=self.bm25_index,
            dense_retriever=dense_backend,
            reranker=reranker,
            rrf_k=self.settings.rrf_k,
            bm25_weight=self.settings.bm25_weight,
            dense_weight=self.settings.dense_weight,
            candidate_k=self.settings.retrieval_candidates,
        )
        self.sessions = SessionManager(
            ttl_seconds=self.settings.session_ttl_seconds,
            max_messages=self.settings.max_history_messages,
        )
        self._hydrate_bm25()

    def _hydrate_bm25(self) -> None:
        """Rebuild in-memory BM25 index from persisted ChromaDB chunks on startup."""
        if self._chroma is None:
            return
        with self._lock:
            docs = self._chroma.get_all_documents()
            self.bm25_index.clear()
            if docs:
                self.bm25_index.add_documents(docs)

    def chunk_count(self) -> int:
        with self._lock:
            if self._chroma is not None:
                return self._chroma.count()
            return self.bm25_index.size

    def set_status(self, filename: str, status: str) -> None:
        with self._status_lock:
            self._processing_status[filename] = status

    def get_statuses(self) -> dict[str, str]:
        with self._status_lock:
            return dict(self._processing_status)

    def clear_status(self, filename: str) -> None:
        with self._status_lock:
            self._processing_status.pop(filename, None)

    def ingest_file(self, filepath: Path) -> int:
        """Parse, chunk, embed, and index a single file into both ChromaDB and BM25."""
        name = filepath.name
        self.set_status(name, "parsing")
        try:
            docs = load_file(filepath)
            if not docs:
                self.set_status(name, "error: empty or unparseable document")
                return 0

            self.set_status(name, "chunking")
            chunks = chunk_documents(
                docs,
                text_chunk_size=self.settings.text_chunk_size,
                text_chunk_overlap=self.settings.text_chunk_overlap,
                code_chunk_size=self.settings.code_chunk_size,
                code_chunk_overlap=self.settings.code_chunk_overlap,
            )
            if not chunks:
                self.set_status(name, "error: no chunks generated")
                return 0

            self.set_status(name, "indexing")
            with self._lock:
                if self._chroma is not None:
                    # Replace previous chunks for the same filename cleanly.
                    old_ids = self._chroma.delete_by_file_name(name)
                    if old_ids:
                        self.bm25_index.remove_by_ids(old_ids)
                    self._chroma.upsert_chunks(chunks)

                self.bm25_index.add_documents(
                    [
                        IndexedDocument(
                            doc_id=c.chunk_id, text=c.text, metadata=dict(c.metadata)
                        )
                        for c in chunks
                    ]
                )
            self.set_status(name, "done")
            return len(chunks)
        except Exception as exc:
            self.set_status(name, f"error: {exc}")
            raise

    def ingest_directory(self, directory: Path | None = None) -> dict[str, int]:
        """Recursively ingest all visible files inside ``directory``."""
        root = directory or self.settings.data_dir
        summary: dict[str, int] = {}
        if not root.exists():
            return summary
        for filepath in sorted(root.rglob("*")):
            if not filepath.is_file():
                continue
            if filepath.name.startswith(".") or filepath.suffix.lower() in {".tmp", ".temp"}:
                continue
            summary[filepath.name] = self.ingest_file(filepath)
        return summary

    def list_documents(self) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        if not self.settings.data_dir.exists():
            return files
        for path in sorted(self.settings.data_dir.rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                files.append(
                    {
                        "name": path.name,
                        "size": path.stat().st_size,
                        "type": path.suffix.lower() or "text",
                    }
                )
        return files

    def delete_document(self, filename: str) -> int:
        """Delete a file from disk and purge all associated vector & BM25 chunks."""
        safe_name = Path(filename).name
        if safe_name != filename or safe_name in {"", ".", ".."}:
            raise ValueError(f"Invalid filename: {filename}")

        target = (self.settings.data_dir / safe_name).resolve()
        data_root = self.settings.data_dir.resolve()
        if data_root not in target.parents:
            raise ValueError("Path traversal detected.")
        if not target.exists():
            raise FileNotFoundError(safe_name)

        status = self.get_statuses().get(safe_name, "")
        if status and status != "done" and not status.startswith("error"):
            raise RuntimeError(f"File is currently processing ({status}).")

        removed_chunks = 0
        with self._lock:
            if self._chroma is not None:
                deleted_ids = self._chroma.delete_by_file_name(safe_name)
                removed_chunks = len(deleted_ids)
                if deleted_ids:
                    self.bm25_index.remove_by_ids(deleted_ids)
            else:
                matching = [
                    doc_id
                    for doc_id, doc in list(self.bm25_index._docs.items())
                    if doc.metadata.get("file_name") == safe_name
                ]
                removed_chunks = self.bm25_index.remove_by_ids(matching)

        target.unlink()
        self.clear_status(safe_name)
        return removed_chunks

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: str = "hybrid",
    ) -> list[RetrievedChunk]:
        k = top_k or self.settings.retrieval_top_k
        with self._lock:
            return self.retriever.retrieve(query, top_k=k, mode=mode)

    def close(self) -> None:
        if self._chroma is not None:
            self._chroma.close()
