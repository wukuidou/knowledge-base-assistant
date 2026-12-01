"""Hybrid retrieval engine: Okapi BM25 + Dense Vector Search + RRF + Optional Rerank."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

try:
    import jieba  # type: ignore
except ImportError:  # pragma: no cover - fallback tokenizer is always available
    jieba = None


_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_+#.-]+|[\u4e00-\u9fff]+")
_CJK_PATTERN = re.compile(r"^[\u4e00-\u9fff]+$")


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize mixed Chinese/English technical text for BM25 indexing.

    - English / alphanumeric / code identifiers are lowercased and preserved intact.
    - Chinese spans use ``jieba`` when installed, or fall back to character
      unigrams + bigrams so zero external tokenizer assets are required.
    """
    tokens: list[str] = []
    for span in _TOKEN_PATTERN.findall(text):
        if _CJK_PATTERN.match(span):
            if jieba is not None:
                tokens.extend(t.strip() for t in jieba.lcut_for_search(span) if t.strip())
            else:
                # Character unigrams + bigrams balance recall and phrase precision.
                tokens.extend(list(span))
                if len(span) >= 2:
                    tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
        else:
            cleaned = span.lower().strip(".-")
            if cleaned:
                tokens.append(cleaned)
    return tokens


@dataclass
class IndexedDocument:
    """In-memory document representation stored in the BM25 index."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    """Unified retrieval result returned by BM25, Dense, Hybrid, or Rerank stages."""

    doc_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None


class BM25Index:
    """Standard Okapi BM25 inverted index supporting dynamic rebuilds."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, IndexedDocument] = {}
        self._doc_tf: dict[str, Counter[str]] = {}
        self._doc_len: dict[str, int] = {}
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    @property
    def size(self) -> int:
        return len(self._docs)

    def clear(self) -> None:
        self._docs.clear()
        self._doc_tf.clear()
        self._doc_len.clear()
        self._df.clear()
        self._avgdl = 0.0

    def add_documents(self, documents: Sequence[IndexedDocument]) -> None:
        for doc in documents:
            if doc.doc_id in self._docs:
                self._remove_single(doc.doc_id)
            tokens = tokenize_bilingual(doc.text)
            tf = Counter(tokens)
            self._docs[doc.doc_id] = doc
            self._doc_tf[doc.doc_id] = tf
            self._doc_len[doc.doc_id] = len(tokens)
            for term in tf:
                self._df[term] += 1
        self._recompute_avgdl()

    def remove_by_ids(self, doc_ids: Sequence[str]) -> int:
        removed = 0
        for doc_id in doc_ids:
            if doc_id in self._docs:
                self._remove_single(doc_id)
                removed += 1
        if removed:
            self._recompute_avgdl()
        return removed

    def _remove_single(self, doc_id: str) -> None:
        tf = self._doc_tf.pop(doc_id, Counter())
        for term in tf:
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
        self._doc_len.pop(doc_id, None)
        self._docs.pop(doc_id, None)

    def _recompute_avgdl(self) -> None:
        total_len = sum(self._doc_len.values())
        self._avgdl = (total_len / len(self._docs)) if self._docs else 0.0

    def _idf(self, term: str) -> float:
        n_docs = len(self._docs)
        df = self._df.get(term, 0)
        if n_docs == 0 or df == 0:
            return 0.0
        # Robertson-Sparck Jones IDF with +1 smoothing to stay non-negative.
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        if not self._docs or top_k <= 0:
            return []
        query_tokens = tokenize_bilingual(query)
        if not query_tokens:
            return []

        scores: dict[str, float] = {}
        avgdl = self._avgdl or 1.0

        for term in set(query_tokens):
            idf = self._idf(term)
            if idf <= 0.0:
                continue
            for doc_id, tf_map in self._doc_tf.items():
                freq = tf_map.get(term, 0)
                if freq == 0:
                    continue
                dl = self._doc_len[doc_id]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (freq * (self.k1 + 1.0) / denom)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results: list[RetrievedChunk] = []
        for rank, (doc_id, score) in enumerate(ranked, start=1):
            doc = self._docs[doc_id]
            results.append(
                RetrievedChunk(
                    doc_id=doc_id,
                    text=doc.text,
                    score=score,
                    metadata=dict(doc.metadata),
                    bm25_rank=rank,
                )
            )
        return results


class DenseRetrieverProtocol(Protocol):
    """Minimal protocol required from any dense vector backend."""

    def search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        ...


class RerankerProtocol(Protocol):
    """Minimal protocol for a second-stage cross-encoder reranker."""

    def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        ...


class CrossEncoderReranker:
    """Optional sentence-transformers CrossEncoder reranker (lazy loaded)."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._ensure_loaded()
        pairs = [(query, c.text) for c in candidates]
        raw_scores = model.predict(pairs)
        scored: list[RetrievedChunk] = []
        for cand, raw in zip(candidates, raw_scores):
            scored.append(
                RetrievedChunk(
                    doc_id=cand.doc_id,
                    text=cand.text,
                    score=float(raw),
                    metadata=dict(cand.metadata),
                    bm25_rank=cand.bm25_rank,
                    dense_rank=cand.dense_rank,
                    rerank_score=float(raw),
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def reciprocal_rank_fusion(
    bm25_results: Sequence[RetrievedChunk],
    dense_results: Sequence[RetrievedChunk],
    *,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse sparse (BM25) and dense rankings with Reciprocal Rank Fusion (RRF).

    RRF formula: score(d) = sum_i w_i / (rrf_k + rank_i(d)).
    Because RRF depends only on rank positions, it avoids fragile score-scale calibration.
    """
    fused_scores: dict[str, float] = {}
    merged: dict[str, RetrievedChunk] = {}

    for rank, item in enumerate(bm25_results, start=1):
        fused_scores[item.doc_id] = fused_scores.get(item.doc_id, 0.0) + (
            bm25_weight / (rrf_k + rank)
        )
        merged[item.doc_id] = RetrievedChunk(
            doc_id=item.doc_id,
            text=item.text,
            score=fused_scores[item.doc_id],
            metadata=dict(item.metadata),
            bm25_rank=rank,
            dense_rank=None,
        )

    for rank, item in enumerate(dense_results, start=1):
        fused_scores[item.doc_id] = fused_scores.get(item.doc_id, 0.0) + (
            dense_weight / (rrf_k + rank)
        )
        existing = merged.get(item.doc_id)
        if existing is not None:
            existing.dense_rank = rank
            existing.score = fused_scores[item.doc_id]
        else:
            merged[item.doc_id] = RetrievedChunk(
                doc_id=item.doc_id,
                text=item.text,
                score=fused_scores[item.doc_id],
                metadata=dict(item.metadata),
                bm25_rank=None,
                dense_rank=rank,
            )

    ranked = sorted(merged.values(), key=lambda c: c.score, reverse=True)
    return ranked[:top_k]


class HybridRetriever:
    """Combines BM25 + Dense Vector search via RRF, with optional Cross-Encoder reranking."""

    def __init__(
        self,
        bm25_index: BM25Index,
        dense_retriever: DenseRetrieverProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        *,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_k: int = 20,
    ) -> None:
        self.bm25_index = bm25_index
        self.dense_retriever = dense_retriever
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> list[RetrievedChunk]:
        """Run retrieval in ``hybrid``, ``bm25``, or ``dense`` mode."""
        fetch_k = max(top_k, self.candidate_k)

        if mode == "bm25" or self.dense_retriever is None:
            candidates = self.bm25_index.search(query, top_k=fetch_k)
        elif mode == "dense":
            candidates = self.dense_retriever.search(query, top_k=fetch_k)
        else:
            bm25_hits = self.bm25_index.search(query, top_k=fetch_k)
            dense_hits = self.dense_retriever.search(query, top_k=fetch_k)
            candidates = reciprocal_rank_fusion(
                bm25_hits,
                dense_hits,
                rrf_k=self.rrf_k,
                bm25_weight=self.bm25_weight,
                dense_weight=self.dense_weight,
                top_k=fetch_k,
            )

        if self.reranker is not None and candidates:
            return self.reranker.rerank(query, candidates, top_k=top_k)
        return candidates[:top_k]


class InMemoryDenseRetriever:
    """Lightweight cosine-similarity vector retriever for offline eval and unit tests."""

    def __init__(self, embed_fn: Callable[[Sequence[str]], list[list[float]]]) -> None:
        self._embed_fn = embed_fn
        self._docs: list[IndexedDocument] = []
        self._vectors: list[list[float]] = []

    def add_documents(self, documents: Sequence[IndexedDocument]) -> None:
        if not documents:
            return
        embeddings = self._embed_fn([d.text for d in documents])
        self._docs.extend(documents)
        self._vectors.extend(embeddings)

    def search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        if not self._docs or top_k <= 0:
            return []
        q_vec = self._embed_fn([query])[0]
        scored = [
            (_cosine_similarity(q_vec, vec), doc)
            for doc, vec in zip(self._docs, self._vectors)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(
                doc_id=doc.doc_id,
                text=doc.text,
                score=score,
                metadata=dict(doc.metadata),
                dense_rank=rank,
            )
            for rank, (score, doc) in enumerate(scored[:top_k], start=1)
        ]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
