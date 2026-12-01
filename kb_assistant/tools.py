"""Safe built-in tools and tool registry for the RAG Agent."""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable


# ---- AST-based safe arithmetic evaluator (replaces unsafe eval) ----

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_MAX_EXPRESSION_LENGTH = 200
_MAX_EXPONENT = 1000
_MAX_ABS_VALUE = 1e100


class UnsafeExpressionError(ValueError):
    """Raised when an expression contains disallowed AST syntax or unsafe bounds."""


def safe_calculate(expression: str) -> float:
    """Safely evaluate a mathematical expression using an AST allowlist.

    Blocks attribute access, imports, comprehensions, lambdas, arbitrary calls,
    and exponentiation DoS attacks (e.g., ``9**9**9``).
    """
    expr = expression.strip()
    if not expr:
        raise UnsafeExpressionError("Expression must not be empty.")
    if len(expr) > _MAX_EXPRESSION_LENGTH:
        raise UnsafeExpressionError(
            f"Expression exceeds {_MAX_EXPRESSION_LENGTH} characters."
        )

    # Accept common user-entered unicode math symbols.
    expr = (
        expr.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("^", "**")
    )

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid syntax: {exc.msg}") from exc

    value = _eval_node(tree.body)
    if not math.isfinite(value) or abs(value) > _MAX_ABS_VALUE:
        raise UnsafeExpressionError("Result exceeds safe numeric bounds.")
    return value


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpressionError("Only numeric constants are allowed.")
        return float(node.value)

    if isinstance(node, ast.Name):
        key = node.id.lower()
        if key in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[key]
        raise UnsafeExpressionError(f"Unknown identifier: {node.id}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"Disallowed unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"Disallowed operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise UnsafeExpressionError(f"Exponent exceeds limit ({_MAX_EXPONENT}).")
            if left == 0 and right < 0:
                raise UnsafeExpressionError("Division by zero.")
            if left < 0 and not float(right).is_integer():
                raise UnsafeExpressionError("Complex numbers are not supported.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise UnsafeExpressionError("Division by zero.")
        try:
            result = op_fn(left, right)
        except OverflowError as exc:
            raise UnsafeExpressionError("Arithmetic overflow.") from exc
        if abs(result) > _MAX_ABS_VALUE:
            raise UnsafeExpressionError("Intermediate result exceeds safe numeric bounds.")
        return float(result)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise UnsafeExpressionError("Only simple allowlisted math functions are allowed.")
        fn_name = node.func.id.lower()
        fn = _SAFE_FUNCS.get(fn_name)
        if fn is None:
            raise UnsafeExpressionError(f"Function not allowed: {node.func.id}")
        args = [_eval_node(arg) for arg in node.args]
        try:
            return float(fn(*args))
        except (TypeError, ValueError, OverflowError) as exc:
            raise UnsafeExpressionError(f"Math function error: {exc}") from exc

    raise UnsafeExpressionError(f"Disallowed syntax element: {type(node).__name__}")


def format_calculation(expression: str) -> str:
    """Evaluate a math expression and format a concise human-readable result."""
    try:
        val = safe_calculate(expression)
    except UnsafeExpressionError as exc:
        return f"Calculation error: {exc}"
    if val.is_integer():
        return f"{expression} = {int(val)}"
    return f"{expression} = {val:.6g}"


def get_current_time() -> str:
    """Return local date and time."""
    now = datetime.now()
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return f"{now.strftime('%Y-%m-%d')} ({weekdays[now.weekday()]}) {now.strftime('%H:%M:%S')}"


# ---- Tool registry supporting OpenAI Function Calling schemas ----


@dataclass(frozen=True)
class ToolSpec:
    """Metadata and callable binding for a single agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Stores callable tools and exports OpenAI-compatible function schemas."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return f"Unknown tool '{name}'. Available tools: {', '.join(self.names())}"
        try:
            return str(spec.handler(**arguments))
        except TypeError as exc:
            return f"Invalid arguments for tool '{name}': {exc}"
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            return f"Tool '{name}' failed: {exc}"


def build_default_registry(search_fn: Callable[[str, int], str]) -> ToolRegistry:
    """Build the default tool set: knowledge search, safe calculator, clock."""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="search_knowledge_base",
            description=(
                "Search the local knowledge base using hybrid BM25 + semantic retrieval. "
                "Use this when the question asks about stored documents, technical concepts, "
                "or factual definitions."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query with key concepts or exact terms.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top chunks to return (1-10).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
            handler=lambda query, top_k=5: search_fn(query, max(1, min(int(top_k), 10))),
        )
    )
    registry.register(
        ToolSpec(
            name="calculate",
            description=(
                "Safely evaluate an arithmetic or math expression "
                "(supports +, -, *, /, **, sqrt, log, sin, cos, pi, e)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression, e.g. '(3.14 * 5**2) / 2'.",
                    }
                },
                "required": ["expression"],
            },
            handler=lambda expression: format_calculation(expression),
        )
    )
    registry.register(
        ToolSpec(
            name="get_current_time",
            description="Return the current local date and time.",
            parameters={"type": "object", "properties": {}},
            handler=lambda: get_current_time(),
        )
    )
    return registry
