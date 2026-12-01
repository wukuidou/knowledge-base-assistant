"""Unit tests for AssistantEngine (native tool calling, ReAct fallback, and streaming)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from pathlib import Path

from kb_assistant.agent import AssistantEngine
from kb_assistant.config import Settings
from kb_assistant.store import HashEmbeddingProvider, KnowledgeStore


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _FakeLLMClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def _make_choice(content: str = "", tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _make_tool_call(call_id: str, name: str, args: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _create_temp_store(tmp_path: Path) -> KnowledgeStore:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "guide.md").write_text(
        "# RRF 融合\n\nReciprocal Rank Fusion 常使用平滑常数 k = 60 来融合 BM25 与向量检索。",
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
    return store


def test_agent_native_tool_calling_and_sources(tmp_path: Path):
    store = _create_temp_store(tmp_path)
    try:
        fake_llm = _FakeLLMClient(
            [
                _make_choice(
                    tool_calls=[
                        _make_tool_call("tc_1", "search_knowledge_base", {"query": "RRF k=60"}),
                        _make_tool_call("tc_2", "calculate", {"expression": "1 / (60 + 1)"}),
                    ]
                ),
                _make_choice(content="根据知识库，RRF 默认 k=60，排名第 1 的倒数分为 1/61 ≈ 0.01639。"),
            ]
        )
        engine = AssistantEngine(store=store, llm_client=fake_llm)
        resp = engine.ask("RRF 的 k 是多少？顺便算下 1/(60+1)", session_id="s1", mode="agent")

        assert "k=60" in resp.answer
        assert len(resp.tool_calls) == 2
        assert resp.tool_calls[0].tool == "search_knowledge_base"
        assert resp.tool_calls[1].tool == "calculate"
        assert len(resp.sources) >= 1
        assert resp.sources[0].file_name == "guide.md"
        # History persisted for multi-turn follow-up.
        assert len(store.sessions.get_history("s1")) == 2
    finally:
        store.close()


def test_agent_react_fallback_when_native_tools_unsupported(tmp_path: Path):
    store = _create_temp_store(tmp_path)
    try:
        fake_llm = _FakeLLMClient(
            [
                RuntimeError("tools parameter not supported by backend"),
                _make_choice(content='ACTION: calculate, ARGS: {"expression": "12 * 12"}'),
                _make_choice(content="12 乘以 12 等于 144。"),
            ]
        )
        engine = AssistantEngine(store=store, llm_client=fake_llm)
        events = list(engine.stream_answer("12*12等于多少", session_id="s2", mode="agent"))

        event_types = [e["event"] for e in events]
        assert "tool_call" in event_types
        assert "tool_result" in event_types
        assert "delta" in event_types
        assert event_types[-1] == "done"

        combined = "".join(e["data"]["text"] for e in events if e["event"] == "delta")
        assert "144" in combined
    finally:
        store.close()
