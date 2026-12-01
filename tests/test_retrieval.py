"""Unit tests for bilingual tokenization, Okapi BM25, RRF fusion, and HybridRetriever."""

from __future__ import annotations

from pathlib import Path

from kb_assistant.evaluate import evaluate_retrieval
from kb_assistant.retrieval import (
    BM25Index,
    HybridRetriever,
    IndexedDocument,
    InMemoryDenseRetriever,
    RetrievedChunk,
    reciprocal_rank_fusion,
    tokenize_bilingual,
)
from kb_assistant.store import HashEmbeddingProvider


def test_bilingual_tokenization():
    tokens = tokenize_bilingual("Okapi BM25 与 RRF 倒数排名融合")
    assert "okapi" in tokens
    assert "bm25" in tokens
    assert "rrf" in tokens
    assert any("倒" in t or "倒数" in t for t in tokens)


def test_bm25_ranks_exact_technical_match_first():
    index = BM25Index()
    index.add_documents(
        [
            IndexedDocument("d1", "FastAPI uses lifespan context managers for startup and shutdown."),
            IndexedDocument("d2", "Okapi BM25 uses k1=1.5 and b=0.75 for lexical scoring."),
            IndexedDocument("d3", "PostgreSQL supports B-Tree and GIN indexes."),
        ]
    )

    hits = index.search("BM25 k1 b lexical", top_k=2)
    assert hits[0].doc_id == "d2"
    assert hits[0].bm25_rank == 1

    # Removing a document updates index cleanly.
    assert index.remove_by_ids(["d2"]) == 1
    hits_after = index.search("BM25 k1 b", top_k=2)
    assert all(h.doc_id != "d2" for h in hits_after)


def test_rrf_boosts_documents_present_in_both_rankings():
    bm25_hits = [
        RetrievedChunk(doc_id="a", text="doc A", score=10.0, bm25_rank=1),
        RetrievedChunk(doc_id="b", text="doc B", score=8.0, bm25_rank=2),
    ]
    dense_hits = [
        RetrievedChunk(doc_id="c", text="doc C", score=0.95, dense_rank=1),
        RetrievedChunk(doc_id="b", text="doc B", score=0.90, dense_rank=2),
    ]

    fused = reciprocal_rank_fusion(bm25_hits, dense_hits, rrf_k=60, top_k=3)
    # "b" appears at rank 2 in BOTH sparse and dense lists, so RRF places it first.
    assert fused[0].doc_id == "b"
    assert fused[0].bm25_rank == 2
    assert fused[0].dense_rank == 2


def test_hybrid_retriever_invokes_optional_reranker():
    bm25 = BM25Index()
    docs = [
        IndexedDocument("d1", "Python asyncio event loop"),
        IndexedDocument("d2", "Python asyncio to_thread helper"),
    ]
    bm25.add_documents(docs)
    dense = InMemoryDenseRetriever(embed_fn=HashEmbeddingProvider().embed)
    dense.add_documents(docs)

    class ReverseReranker:
        def rerank(self, query, candidates, top_k):
            return list(reversed(candidates))[:top_k]

    retriever = HybridRetriever(bm25_index=bm25, dense_retriever=dense, reranker=ReverseReranker())
    no_rerank = HybridRetriever(bm25_index=bm25, dense_retriever=dense).retrieve("asyncio", top_k=2)
    with_rerank = retriever.retrieve("asyncio", top_k=2)
    assert with_rerank[0].doc_id == no_rerank[-1].doc_id


def test_offline_retrieval_benchmark_on_sample_data():
    data_dir = Path(__file__).resolve().parent.parent / "data"
    report = evaluate_retrieval(data_dir, embedder=HashEmbeddingProvider())
    assert report["num_cases"] == 12
    assert report["num_chunks"] > 0
    assert report["modes"]["hybrid"]["hit_at_5"] >= 0.9
