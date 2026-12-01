"""Unified RAG & Tool-Calling Agent engine with streaming SSE event support."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

from kb_assistant.config import Settings, get_settings
from kb_assistant.retrieval import RetrievedChunk
from kb_assistant.store import KnowledgeStore
from kb_assistant.tools import ToolRegistry, build_default_registry


RAG_SYSTEM_PROMPT = (
    "You are a precise knowledge base assistant. Answer the user's question strictly "
    "based on the retrieved context snippets. Cite source filenames when helpful. "
    "If the retrieved context does not contain enough evidence, say so honestly instead of guessing."
)

AGENT_SYSTEM_PROMPT = (
    "You are a helpful AI knowledge assistant with access to tools. "
    "Use `search_knowledge_base` whenever the user asks about technical concepts, "
    "stored documents, or facts that may exist in the local knowledge base. "
    "Use `calculate` for arithmetic expressions and `get_current_time` for date/time queries. "
    "For casual greetings or chitchat, reply directly without unnecessary tool calls. "
    "Always base factual claims on tool observations."
)

REACT_FALLBACK_SUFFIX = (
    "\n\nIf function calling is unavailable, invoke a tool using the exact format:\n"
    "ACTION: <tool_name>, ARGS: <json_object>\n"
    "Wait for OBSERVATION before giving your final answer."
)

_REACT_ACTION_RE = re.compile(
    r"ACTION:\s*([a-zA-Z0-9_]+)(?:\s*,?\s*ARGS:\s*(.+))?", re.IGNORECASE
)


@dataclass
class ToolTrace:
    """Audit record of a single tool invocation made by the agent."""

    tool: str
    arguments: dict[str, Any]
    observation: str


@dataclass
class SourceSnippet:
    """Citation metadata returned alongside answers."""

    doc_id: str
    file_name: str
    score: float
    excerpt: str
    bm25_rank: int | None = None
    dense_rank: int | None = None
    section: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "file_name": self.file_name,
            "score": round(self.score, 4),
            "excerpt": self.excerpt,
            "bm25_rank": self.bm25_rank,
            "dense_rank": self.dense_rank,
            "section": self.section,
        }


@dataclass
class AssistantResponse:
    """Complete synchronous response returned by ``AssistantEngine.ask``."""

    question: str
    answer: str
    mode: str
    sources: list[SourceSnippet] = field(default_factory=list)
    tool_calls: list[ToolTrace] = field(default_factory=list)


def _format_chunks_for_prompt(chunks: Sequence[RetrievedChunk]) -> str:
    if not chunks:
        return "No relevant documents found in the knowledge base."
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        fname = chunk.metadata.get("file_name", "unknown")
        sec = chunk.metadata.get("section")
        header = f"[{idx}] {fname}" + (f" > {sec}" if sec else "")
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def _to_source_snippets(chunks: Sequence[RetrievedChunk]) -> list[SourceSnippet]:
    return [
        SourceSnippet(
            doc_id=c.doc_id,
            file_name=str(c.metadata.get("file_name", "unknown")),
            score=float(c.score),
            excerpt=c.text[:240],
            bm25_rank=c.bm25_rank,
            dense_rank=c.dense_rank,
            section=c.metadata.get("section"),
        )
        for c in chunks
    ]


def _parse_tool_args(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    text = raw.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        return {"query": str(parsed)}
    except json.JSONDecodeError:
        cleaned = text.strip("'\"")
        return {"query": cleaned}


class AssistantEngine:
    """Coordinates hybrid retrieval, OpenAI Tool Calling / ReAct loop, and streaming."""

    def __init__(
        self,
        store: KnowledgeStore,
        *,
        settings: Settings | None = None,
        llm_client: Any | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or store.settings or get_settings()
        self._llm_client = llm_client

    def _get_llm_client(self) -> Any:
        if self._llm_client is not None:
            return self._llm_client
        if not self.settings.llm_api_key:
            raise RuntimeError(
                "LLM_API_KEY is not configured. Copy .env.example to .env and set LLM_API_KEY."
            )
        from openai import OpenAI

        self._llm_client = OpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
        )
        return self._llm_client

    def _build_turn_registry(
        self,
        collected_chunks: list[RetrievedChunk],
        retrieval_mode: str,
    ) -> ToolRegistry:
        def _search(query: str, top_k: int = 5) -> str:
            hits = self.store.search(query, top_k=top_k, mode=retrieval_mode)
            seen = {c.doc_id for c in collected_chunks}
            for hit in hits:
                if hit.doc_id not in seen:
                    collected_chunks.append(hit)
                    seen.add(hit.doc_id)
            return _format_chunks_for_prompt(hits)

        return build_default_registry(search_fn=_search)

    def ask(
        self,
        question: str,
        *,
        session_id: str = "default",
        mode: str = "agent",
        retrieval_mode: str = "hybrid",
        top_k: int | None = None,
    ) -> AssistantResponse:
        """Synchronously answer a user question in ``agent`` or ``rag`` mode."""
        answer_parts: list[str] = []
        sources: list[SourceSnippet] = []
        tool_traces: list[ToolTrace] = []

        for event in self.stream_answer(
            question,
            session_id=session_id,
            mode=mode,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
        ):
            etype = event["event"]
            data = event["data"]
            if etype == "delta":
                answer_parts.append(str(data.get("text", "")))
            elif etype == "sources":
                sources = [
                    SourceSnippet(**item) for item in data.get("items", [])
                ]
            elif etype == "tool_result":
                tool_traces.append(
                    ToolTrace(
                        tool=str(data.get("tool", "")),
                        arguments=dict(data.get("arguments", {})),
                        observation=str(data.get("observation", "")),
                    )
                )
            elif etype == "error":
                raise RuntimeError(str(data.get("message", "Unknown assistant error")))

        return AssistantResponse(
            question=question,
            answer="".join(answer_parts).strip(),
            mode=mode,
            sources=sources,
            tool_calls=tool_traces,
        )

    def stream_answer(
        self,
        question: str,
        *,
        session_id: str = "default",
        mode: str = "agent",
        retrieval_mode: str = "hybrid",
        top_k: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield structured events for SSE streaming and synchronous consumers."""
        history = self.store.sessions.get_history(session_id)

        if mode == "rag":
            yield from self._run_rag_stream(
                question,
                history=history,
                session_id=session_id,
                retrieval_mode=retrieval_mode,
                top_k=top_k or self.settings.retrieval_top_k,
            )
            return

        yield from self._run_agent_stream(
            question,
            history=history,
            session_id=session_id,
            retrieval_mode=retrieval_mode,
        )

    def _run_rag_stream(
        self,
        question: str,
        *,
        history: list[dict[str, str]],
        session_id: str,
        retrieval_mode: str,
        top_k: int,
    ) -> Iterator[dict[str, Any]]:
        yield {"event": "status", "data": {"message": f"Retrieving ({retrieval_mode})..."}}
        chunks = self.store.search(question, top_k=top_k, mode=retrieval_mode)
        snippets = _to_source_snippets(chunks)
        yield {"event": "sources", "data": {"items": [s.to_dict() for s in snippets]}}

        context = _format_chunks_for_prompt(chunks)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            *history,
            {
                "role": "user",
                "content": f"Retrieved context:\n{context}\n\nUser question: {question}",
            },
        ]

        client = self._get_llm_client()
        full_answer = yield from self._stream_llm_completion(client, messages)
        self.store.sessions.append_turn(session_id, question, full_answer)
        yield {"event": "done", "data": {"mode": "rag", "session_id": session_id}}

    def _run_agent_stream(
        self,
        question: str,
        *,
        history: list[dict[str, str]],
        session_id: str,
        retrieval_mode: str,
    ) -> Iterator[dict[str, Any]]:
        collected_chunks: list[RetrievedChunk] = []
        registry = self._build_turn_registry(collected_chunks, retrieval_mode)
        tools_schema = registry.openai_schemas()
        client = self._get_llm_client()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            *history,
            {"role": "user", "content": question},
        ]

        final_answer = ""
        use_native_tools = True

        for step in range(1, self.settings.max_agent_steps + 1):
            yield {
                "event": "status",
                "data": {"message": f"Agent reasoning (step {step})..."},
            }

            if use_native_tools:
                try:
                    resp = client.chat.completions.create(
                        model=self.settings.llm_model,
                        messages=messages,
                        tools=tools_schema,
                        tool_choice="auto",
                        temperature=self.settings.llm_temperature,
                    )
                except Exception:
                    # Smooth fallback for endpoints that do not support `tools`.
                    use_native_tools = False
                    messages[0] = {
                        "role": "system",
                        "content": AGENT_SYSTEM_PROMPT + REACT_FALLBACK_SUFFIX,
                    }
                    resp = client.chat.completions.create(
                        model=self.settings.llm_model,
                        messages=messages,
                        temperature=self.settings.llm_temperature,
                    )
            else:
                resp = client.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=messages,
                    temperature=self.settings.llm_temperature,
                )

            choice_msg = resp.choices[0].message
            native_tool_calls = getattr(choice_msg, "tool_calls", None) or []
            content_text = getattr(choice_msg, "content", None) or ""

            # Branch 1: Native OpenAI Function Calling
            if native_tool_calls:
                assistant_record: dict[str, Any] = {
                    "role": "assistant",
                    "content": content_text,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in native_tool_calls
                    ],
                }
                messages.append(assistant_record)

                for tc in native_tool_calls:
                    tool_name = tc.function.name
                    args = _parse_tool_args(tc.function.arguments)
                    # Normalize single-arg fallback for calculate tool.
                    if tool_name == "calculate" and "expression" not in args and "query" in args:
                        args = {"expression": args["query"]}
                    yield {
                        "event": "tool_call",
                        "data": {"step": step, "tool": tool_name, "arguments": args},
                    }
                    observation = registry.execute(tool_name, args)
                    yield {
                        "event": "tool_result",
                        "data": {
                            "step": step,
                            "tool": tool_name,
                            "arguments": args,
                            "observation": observation[:1000],
                        },
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": observation[:2500],
                        }
                    )
                continue

            # Branch 2: ReAct text protocol fallback
            react_match = _REACT_ACTION_RE.search(content_text)
            if react_match:
                tool_name = react_match.group(1).strip()
                raw_args = react_match.group(2)
                args = _parse_tool_args(raw_args)
                if tool_name == "calculate" and "expression" not in args and "query" in args:
                    args = {"expression": args["query"]}
                if tool_name == "get_current_time":
                    args = {}

                messages.append({"role": "assistant", "content": content_text})
                yield {
                    "event": "tool_call",
                    "data": {"step": step, "tool": tool_name, "arguments": args},
                }
                observation = registry.execute(tool_name, args)
                yield {
                    "event": "tool_result",
                    "data": {
                        "step": step,
                        "tool": tool_name,
                        "arguments": args,
                        "observation": observation[:1000],
                    },
                }
                messages.append(
                    {"role": "user", "content": f"OBSERVATION:\n{observation[:2500]}"}
                )
                continue

            # Branch 3: Final answer reached
            final_answer = content_text
            break
        else:
            # Max steps reached: synthesize a final streamed answer from gathered context.
            messages.append(
                {
                    "role": "user",
                    "content": "Please provide the final concise answer using the observations gathered above.",
                }
            )
            final_answer = yield from self._stream_llm_completion(client, messages)

        if collected_chunks:
            snippets = _to_source_snippets(collected_chunks)
            yield {"event": "sources", "data": {"items": [s.to_dict() for s in snippets]}}

        if final_answer:
            # Emit chunked deltas so SSE clients always receive smooth incremental rendering.
            for piece in _chunk_for_stream(final_answer):
                yield {"event": "delta", "data": {"text": piece}}

        self.store.sessions.append_turn(session_id, question, final_answer)
        yield {"event": "done", "data": {"mode": "agent", "session_id": session_id}}

    def _stream_llm_completion(
        self, client: Any, messages: list[dict[str, Any]]
    ) -> Iterator[dict[str, Any]]:
        """Call the LLM with ``stream=True`` and fall back gracefully if unsupported."""
        pieces: list[str] = []
        try:
            stream = client.chat.completions.create(
                model=self.settings.llm_model,
                messages=messages,
                temperature=self.settings.llm_temperature,
                stream=True,
            )
            for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                text = getattr(delta, "content", None) if delta is not None else None
                if text:
                    pieces.append(text)
                    yield {"event": "delta", "data": {"text": text}}
        except TypeError:
            resp = client.chat.completions.create(
                model=self.settings.llm_model,
                messages=messages,
                temperature=self.settings.llm_temperature,
            )
            text = resp.choices[0].message.content or ""
            pieces.append(text)
            for piece in _chunk_for_stream(text):
                yield {"event": "delta", "data": {"text": piece}}
        return "".join(pieces)


def _chunk_for_stream(text: str, step: int = 24) -> list[str]:
    return [text[i : i + step] for i in range(0, len(text), step)] if text else []
