"""Reproducible retrieval benchmark (BM25 vs Dense vs Hybrid RRF) and optional LLM eval."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kb_assistant.chunking import chunk_documents, load_file
from kb_assistant.config import get_settings
from kb_assistant.retrieval import (
    BM25Index,
    HybridRetriever,
    IndexedDocument,
    InMemoryDenseRetriever,
)
from kb_assistant.store import (
    EmbeddingProvider,
    HashEmbeddingProvider,
    HuggingFaceEmbeddingProvider,
    OpenAIEmbeddingProvider,
)


@dataclass(frozen=True)
class RetrievalCase:
    """Single retrieval benchmark case with ground-truth expected keyword/file."""

    question: str
    expected_file: str
    expected_terms: tuple[str, ...]


DEFAULT_BENCHMARK: tuple[RetrievalCase, ...] = (
    RetrievalCase(
        question="RRF 倒数排名融合公式里的常数 k 一般取多少，为什么不需要分数归一化？",
        expected_file="rag_architecture.md",
        expected_terms=("rrf", "60"),
    ),
    RetrievalCase(
        question="Okapi BM25 中的参数 k1 和 b 分别控制什么？",
        expected_file="rag_architecture.md",
        expected_terms=("k1", "b"),
    ),
    RetrievalCase(
        question="Cross-Encoder Reranker 和 Bi-Encoder 双塔模型的核心区别是什么？",
        expected_file="rag_architecture.md",
        expected_terms=("cross-encoder", "bi-encoder"),
    ),
    RetrievalCase(
        question="RAG 系统离线评估常用的 Recall@K 和 MRR 分别衡量什么？",
        expected_file="rag_architecture.md",
        expected_terms=("recall@k", "mrr"),
    ),
    RetrievalCase(
        question="为什么代码文件通常采用比自然语言更小的 chunk_size？",
        expected_file="rag_architecture.md",
        expected_terms=("chunk_size", "代码"),
    ),
    RetrievalCase(
        question="Faithfulness 忠实度低通常说明 RAG 哪个环节出了问题？",
        expected_file="rag_architecture.md",
        expected_terms=("faithfulness", "幻觉"),
    ),
    RetrievalCase(
        question="Python 的 GIL 对 CPU 密集型任务和 I/O 密集型任务分别有什么影响？",
        expected_file="python_concurrency.md",
        expected_terms=("gil", "cpu"),
    ),
    RetrievalCase(
        question="asyncio 事件循环里如果调用了阻塞式同步函数，应该怎么避免卡住主循环？",
        expected_file="python_concurrency.md",
        expected_terms=("to_thread", "asyncio"),
    ),
    RetrievalCase(
        question="FastAPI 为什么推荐用 lifespan 替代已弃用的 on_event 钩子？",
        expected_file="python_concurrency.md",
        expected_terms=("lifespan", "on_event"),
    ),
    RetrievalCase(
        question="SSE (Server-Sent Events) 相比 WebSocket 在 LLM 流式输出场景有什么优势？",
        expected_file="python_concurrency.md",
        expected_terms=("sse", "text/event-stream"),
    ),
    RetrievalCase(
        question="multiprocessing 和 threading 应该根据什么原则选型？",
        expected_file="python_concurrency.md",
        expected_terms=("multiprocessing", "threading"),
    ),
    RetrievalCase(
        question="在多线程共享内存状态时，RLock 和 Lock 的主要区别是什么？",
        expected_file="python_concurrency.md",
        expected_terms=("rlock", "重入"),
    ),
)


def _is_hit(text: str, file_name: str, case: RetrievalCase) -> bool:
    if file_name != case.expected_file:
        return False
    lowered = text.lower()
    return all(term.lower() in lowered for term in case.expected_terms)


def evaluate_retrieval(
    data_dir: Path,
    embedder: EmbeddingProvider,
    cases: tuple[RetrievalCase, ...] = DEFAULT_BENCHMARK,
) -> dict[str, Any]:
    """Run an offline comparative retrieval benchmark across BM25, Dense, and Hybrid RRF."""
    raw_docs = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            raw_docs.extend(load_file(path))
    chunks = chunk_documents(raw_docs)
    indexed = [
        IndexedDocument(doc_id=c.chunk_id, text=c.text, metadata=c.metadata)
        for c in chunks
    ]

    bm25 = BM25Index()
    bm25.add_documents(indexed)
    dense = InMemoryDenseRetriever(embed_fn=embedder.embed)
    dense.add_documents(indexed)
    hybrid = HybridRetriever(bm25_index=bm25, dense_retriever=dense)

    report: dict[str, Any] = {
        "num_chunks": len(indexed),
        "num_cases": len(cases),
        "modes": {},
    }

    for mode in ("bm25", "dense", "hybrid"):
        hit3 = 0
        hit5 = 0
        mrr_sum = 0.0
        for case in cases:
            results = hybrid.retrieve(case.question, top_k=5, mode=mode)
            first_hit_rank: int | None = None
            for rank, item in enumerate(results, start=1):
                if _is_hit(item.text, str(item.metadata.get("file_name", "")), case):
                    first_hit_rank = rank
                    break
            if first_hit_rank is not None:
                mrr_sum += 1.0 / first_hit_rank
                if first_hit_rank <= 3:
                    hit3 += 1
                if first_hit_rank <= 5:
                    hit5 += 1

        n = max(1, len(cases))
        report["modes"][mode] = {
            "hit_at_3": round(hit3 / n, 4),
            "hit_at_5": round(hit5 / n, 4),
            "mrr": round(mrr_sum / n, 4),
        }

    return report


def _judge_score(client: Any, model: str, prompt: str) -> float:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=120,
        temperature=0,
    )
    text = resp.choices[0].message.content or ""
    match = re.search(r"SCORE:\s*(1\.0|0?\.\d+|1|0)", text)
    return float(match.group(1)) if match else 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval benchmark on sample documents")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--embedding",
        choices=["hash", "huggingface", "openai"],
        default="hash",
        help="Embedding backend for dense arm (hash runs offline with zero downloads)",
    )
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    settings = get_settings()
    if args.embedding == "huggingface":
        embedder: EmbeddingProvider = HuggingFaceEmbeddingProvider(settings.embedding_model)
    elif args.embedding == "openai":
        embedder = OpenAIEmbeddingProvider(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
        )
    else:
        embedder = HashEmbeddingProvider()

    report = evaluate_retrieval(Path(args.data_dir), embedder=embedder)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
