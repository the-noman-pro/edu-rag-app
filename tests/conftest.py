"""Shared fixtures for all tests.

Provides mock DI containers and common state builders to keep tests DRY.
"""

import pytest
from unittest.mock import MagicMock, patch
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Mock DI container
# ---------------------------------------------------------------------------


@dataclass
class MockDeps:
    """A mock dependency container matching workflow.dependencies.Dependencies."""

    llm: Any = None
    retriever: Any = None
    vectorstore: Any = None
    embeddings: Any = None
    answer_chain: Any = None


def _make_mock_deps() -> MockDeps:
    """Create a fresh MockDeps instance with all services mocked."""
    return MockDeps(
        llm=MagicMock(name="mock_llm"),
        retriever=MagicMock(name="mock_retriever"),
        vectorstore=MagicMock(name="mock_vectorstore"),
        embeddings=MagicMock(name="mock_embeddings"),
        answer_chain=MagicMock(name="mock_answer_chain"),
    )


@pytest.fixture
def mock_deps():
    """Provide a MockDeps instance with all services mocked."""
    return _make_mock_deps()


@pytest.fixture
def patch_deps():
    """Patch `deps` in ALL node modules that import it.

    Because each node does `from workflow.dependencies import deps`,
    the `deps` reference lives in each node's own namespace.
    We must patch all of them simultaneously.
    """
    md = _make_mock_deps()

    targets = [
        "workflow.nodes.cache_search.deps",
        "workflow.nodes.retriever.deps",
        "workflow.nodes.generator.deps",
        "workflow.nodes.math_solver.deps",
    ]

    patchers = [patch(t, md) for t in targets]
    for p in patchers:
        p.start()

    yield md

    for p in patchers:
        p.stop()


# ---------------------------------------------------------------------------
# State builders
# ---------------------------------------------------------------------------


def make_state(
    question: str = "What is photosynthesis?",
    context: str = "",
    answer: str = "",
    route: str = "",
    agent: str = "",
    cache_hit: bool = False,
    messages: list | None = None,
) -> dict:
    """Build a minimal state dict for testing."""
    return {
        "question": question,
        "context": context,
        "answer": answer,
        "route": route,
        "agent": agent,
        "cache_hit": cache_hit,
        "messages": messages or [],
    }
