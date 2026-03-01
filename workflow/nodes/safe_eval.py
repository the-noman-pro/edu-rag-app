"""Safe mathematical expression evaluator using the ast module.

Supports: +, -, *, /, //, **, %, and unary negation on numeric literals.
Rejects arbitrary code execution — only whitelisted AST node types are allowed.
"""

import ast
import operator
from typing import Callable, Union

# Whitelisted binary operators
_BINARY_OPS: dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

# Whitelisted unary operators
_UNARY_OPS: dict[type, Callable] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval(expression: str) -> Union[int, float]:
    """Evaluate a mathematical expression safely.

    Args:
        expression: A string containing a math expression (e.g. "2 + 3 * 4").

    Returns:
        The numeric result of the expression.

    Raises:
        ValueError: If the expression contains unsupported operations.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression: {expression}") from exc

    return _eval_node(tree.body)


def _eval_node(node: ast.AST) -> Union[int, float]:
    """Recursively evaluate an AST node."""
    # Numeric literal: 42, 3.14
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    # Binary operation: a + b, a * b, etc.
    if isinstance(node, ast.BinOp):
        op_func = _BINARY_OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return op_func(left, right)

    # Unary operation: -x, +x
    if isinstance(node, ast.UnaryOp):
        op_func = _UNARY_OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_func(_eval_node(node.operand))

    raise ValueError(
        f"Unsupported expression element: {type(node).__name__}. "
        "Only numeric literals and basic arithmetic operators are allowed."
    )
