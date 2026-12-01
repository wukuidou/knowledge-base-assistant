"""Unit tests for safe AST calculator and tool registry."""

from __future__ import annotations

import math

import pytest

from kb_assistant.tools import (
    UnsafeExpressionError,
    build_default_registry,
    format_calculation,
    safe_calculate,
)


def test_safe_calculate_basic_operations():
    assert safe_calculate("1 + 2 * 3") == 7.0
    assert safe_calculate("(10 - 4) / 2") == 3.0
    assert safe_calculate("2 ** 10") == 1024.0
    assert safe_calculate("2^8") == 256.0
    assert safe_calculate("3 × 4 ÷ 2") == 6.0
    assert math.isclose(safe_calculate("sqrt(16) + pi"), 4.0 + math.pi, rel_tol=1e-9)


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo pwned')",
        "open('/etc/passwd').read()",
        "(lambda x: x)(1)",
        "[x for x in range(10)]",
        "9 ** 9 ** 9",
        "10 ** 1001",
        "1 / 0",
        "().__class__.__base__",
        "",
        "True + 1",
    ],
)
def test_safe_calculate_blocks_unsafe_expressions(malicious_expr: str):
    with pytest.raises(UnsafeExpressionError):
        safe_calculate(malicious_expr)


def test_format_calculation_and_registry_execution():
    assert format_calculation("6 * 7") == "6 * 7 = 42"
    assert "Calculation error" in format_calculation("__import__('os')")

    registry = build_default_registry(search_fn=lambda q, k: f"hit:{q}:{k}")
    schemas = registry.openai_schemas()
    names = {s["function"]["name"] for s in schemas}
    assert {"search_knowledge_base", "calculate", "get_current_time"} == names

    assert registry.execute("search_knowledge_base", {"query": "RRF", "top_k": 3}) == "hit:RRF:3"
    assert "42" in registry.execute("calculate", {"expression": "40 + 2"})
    assert "Unknown tool" in registry.execute("nonexistent", {})
