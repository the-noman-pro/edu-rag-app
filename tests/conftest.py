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
    hf_client: Any = None
    vectorstore: Any = None
    model_vectorstore: Any = None
    embeddings: Any = None
    db_connection: Any = None
    data_extractor_chain: Any = None
    model_extractor_chain: Any = None
    query_translator_chain: Any = None
    model_query_translator_chain: Any = None
    reranker_chain: Any = None


def _make_mock_deps() -> MockDeps:
    """Create a fresh MockDeps instance with all services mocked."""
    return MockDeps(
        llm=MagicMock(name="mock_llm"),
        hf_client=MagicMock(name="mock_hf_client"),
        vectorstore=MagicMock(name="mock_vectorstore"),
        model_vectorstore=MagicMock(name="mock_model_vectorstore"),
        embeddings=MagicMock(name="mock_embeddings"),
        db_connection=MagicMock(name="mock_db_connection"),
        data_extractor_chain=MagicMock(name="mock_data_extractor_chain"),
        model_extractor_chain=MagicMock(name="mock_model_extractor_chain"),
        query_translator_chain=MagicMock(name="mock_query_translator_chain"),
        model_query_translator_chain=MagicMock(name="mock_model_query_translator_chain"),
        reranker_chain=MagicMock(name="mock_reranker_chain"),
    )


@pytest.fixture
def mock_deps():
    """Provide a MockDeps instance with all services mocked."""
    return _make_mock_deps()


@pytest.fixture
def patch_deps():
    """Patch `get_deps()` so all nodes receive the same mock container.

    Since nodes call `get_deps()` from `workflow.dependencies`, we
    patch `workflow.dependencies.get_deps` to return our mock container.
    """
    md = _make_mock_deps()

    with patch("workflow.dependencies.get_deps", return_value=md):
        yield md


# ---------------------------------------------------------------------------
# State builders
# ---------------------------------------------------------------------------


def make_pipeline_state(
    dataset_ids: list[str] | None = None,
    raw_cards: dict | None = None,
    cleaned_cards: dict | None = None,
    profiles: dict | None = None,
    model_links: dict | None = None,
    stage: str = "",
) -> dict:
    """Build a minimal pipeline state dict for testing."""
    return {
        "dataset_ids": dataset_ids or [],
        "raw_cards": raw_cards or {},
        "cleaned_cards": cleaned_cards or {},
        "profiles": profiles or {},
        "model_links": model_links or {},
        "stage": stage,
    }


def make_query_state(
    query: str = "What is the best medical dataset for causal LM?",
    results: list | None = None,
) -> dict:
    """Build a minimal query state dict for testing."""
    return {
        "query": query,
        "results": results or [],
    }
