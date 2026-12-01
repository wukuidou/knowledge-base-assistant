"""Unified CLI for document ingestion, interactive chat, and running the API server."""

from __future__ import annotations

import argparse
from pathlib import Path

from kb_assistant.agent import AssistantEngine
from kb_assistant.config import get_settings
from kb_assistant.store import KnowledgeStore


def cmd_ingest(args: argparse.Namespace) -> None:
    settings = get_settings()
    store = KnowledgeStore(settings=settings)
    try:
        target = Path(args.dir) if args.dir else settings.data_dir
        summary = store.ingest_directory(target)
        if not summary:
            print(f"[WARN] No documents found in {target}")
            return
        for name, count in summary.items():
            print(f"  [OK] {name}: {count} chunk(s)")
        print(f"[DONE] Total indexed chunks: {store.chunk_count()}")
    finally:
        store.close()


def cmd_chat(args: argparse.Namespace) -> None:
    settings = get_settings()
    store = KnowledgeStore(settings=settings)
    engine = AssistantEngine(store=store, settings=settings)
    session_id = "cli-session"

    print(f"Knowledge Base Assistant ({args.mode} mode, retrieval={args.retrieval})")
    print("Type 'exit' or 'quit' to stop.\n")
    try:
        while True:
            try:
                question = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                break

            print("AI> ", end="", flush=True)
            for event in engine.stream_answer(
                question,
                session_id=session_id,
                mode=args.mode,
                retrieval_mode=args.retrieval,
            ):
                etype = event["event"]
                data = event["data"]
                if etype == "tool_call":
                    print(f"\n  [tool] {data['tool']}({data['arguments']})", flush=True)
                    print("AI> ", end="", flush=True)
                elif etype == "delta":
                    print(data["text"], end="", flush=True)
            print("\n")
    finally:
        store.close()


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run(
        "kb_assistant.api:get_default_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kb-assistant",
        description="Modular RAG & Tool-Calling Knowledge Base Assistant",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Parse and index documents into ChromaDB + BM25")
    p_ingest.add_argument("--dir", default=None, help="Directory of documents (default: DATA_DIR)")
    p_ingest.set_defaults(func=cmd_ingest)

    p_chat = sub.add_parser("chat", help="Start an interactive CLI chat session")
    p_chat.add_argument("--mode", choices=["agent", "rag"], default="agent")
    p_chat.add_argument("--retrieval", choices=["hybrid", "bm25", "dense"], default="hybrid")
    p_chat.set_defaults(func=cmd_chat)

    p_serve = sub.add_parser("serve", help="Run the FastAPI + Web UI server")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
