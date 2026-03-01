"""String enums for all magic strings used across the graph.

Centralising these constants prevents typos and gives IDE support
for auto-complete and refactoring.
"""

from enum import StrEnum


class Agent(StrEnum):
    """Supervisor classification — which agent handles the question."""

    KNOWLEDGE = "knowledge"
    CALCULATOR = "calculator"


class Route(StrEnum):
    """Router classification — does the question need search or memory."""

    SEARCH = "search"
    MEMORY = "memory"


class CacheResult(StrEnum):
    """Cache lookup result."""

    HIT = "cache_hit"
    MISS = "cache_miss"


class NodeName(StrEnum):
    """LangGraph node identifiers."""

    SUPERVISOR = "supervisor"
    ROUTER = "router"
    CACHE_SEARCH = "cache_search"
    WIKI_RETRIEVE = "wiki_retrieve"
    GENERATE_ANSWER = "generate_answer"
    CALCULATOR = "calculator"
