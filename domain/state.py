"""Shared state passed between all graph nodes.

Uses custom reducers so that fields like `context` and `answer` are not
silently overwritten when a node omits them from its return dict.
The `keep_latest` reducer preserves the most recent non-None value.
"""

from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages


def keep_latest(current: str, new: str) -> str:
    """Reducer: keep the latest non-empty value, preserving current if new is empty."""
    return new if new else current


class State(TypedDict, total=False):
    """Shared state passed between all graph nodes.

    String fields use `keep_latest` reducer to prevent accidental
    overwrites when a node doesn't return a particular key.
    """

    question: Annotated[str, keep_latest]
    context: Annotated[str, keep_latest]
    answer: Annotated[str, keep_latest]
    route: Annotated[str, keep_latest]
    agent: Annotated[str, keep_latest]
    cache_hit: bool
    messages: Annotated[list, add_messages]
