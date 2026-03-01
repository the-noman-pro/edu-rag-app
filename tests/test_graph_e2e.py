"""End-to-end tests for the full graph — all 4 flow paths."""

from unittest.mock import MagicMock, patch
import pytest


@pytest.fixture
def mock_all_services():
    """Patch all external services at the correct DDD module namespaces."""
    mock_supervisor = MagicMock(return_value="education")
    mock_router = MagicMock(return_value="search")
    mock_topic = MagicMock()
    mock_expr = MagicMock()
    mock_answer = MagicMock(return_value="Mock answer")
    mock_retriever = MagicMock()
    mock_vectorstore = MagicMock()
    mock_embeddings = MagicMock()

    mock_deps = MagicMock()
    mock_deps.retriever = mock_retriever
    mock_deps.vectorstore = mock_vectorstore
    mock_deps.embeddings = mock_embeddings
    mock_deps.answer_chain = mock_answer

    mocks = {
        "supervisor": mock_supervisor,
        "router": mock_router,
        "topic_extractor": mock_topic,
        "expression_extractor": mock_expr,
        "answer_chain": mock_answer,
        "retriever": mock_retriever,
        "vectorstore": mock_vectorstore,
        "embeddings": mock_embeddings,
    }

    with (
        patch("workflow.nodes.supervisor.supervisor_chain", mock_supervisor),
        patch("workflow.nodes.router.router_chain", mock_router),
        patch("infrastructure.llm.chains.topic_extractor", mock_topic),
        patch("infrastructure.llm.chains.expression_extractor", mock_expr),
        patch("workflow.nodes.cache_search.deps", mock_deps),
        patch("workflow.nodes.retriever.deps", mock_deps),
        patch("workflow.nodes.generator.deps", mock_deps),
        patch("workflow.nodes.math_solver.deps", mock_deps),
    ):
        yield mocks


class TestEducationSearchCacheMissFlow:
    def test_full_education_flow(self, mock_all_services):
        mocks = mock_all_services
        mocks["supervisor"].invoke.return_value = "education"
        mocks["router"].invoke.return_value = "search"
        mocks["vectorstore"].similarity_search_with_score.return_value = []
        mocks["topic_extractor"].invoke.return_value = MagicMock(topic="Gravity")
        mock_doc = MagicMock(page_content="Gravity is a fundamental force of nature.")
        mocks["retriever"].invoke.return_value = [mock_doc]
        mocks["embeddings"].embed_documents.return_value = [[0.1, 0.2]]
        mocks["vectorstore"]._collection = MagicMock()
        mocks["answer_chain"].invoke.return_value = "Gravity pulls objects together."

        from workflow import app

        result = app.invoke(
            {"question": "What is gravity?"},
            config={"configurable": {"thread_id": "test-e2e-1"}},
        )
        assert result["answer"] == "Gravity pulls objects together."
        assert result["agent"] == "education"


class TestEducationCacheHitFlow:
    def test_cache_hit_skips_wikipedia(self, mock_all_services):
        mocks = mock_all_services
        mocks["supervisor"].invoke.return_value = "education"
        mocks["router"].invoke.return_value = "search"
        mock_doc = MagicMock(
            page_content="What is gravity?", metadata={"context": "Gravity is a force."}
        )
        mocks["vectorstore"].similarity_search_with_score.return_value = [
            (mock_doc, 0.01)
        ]
        mocks["answer_chain"].invoke.return_value = "Gravity is a natural force."

        from workflow import app

        result = app.invoke(
            {"question": "Tell me about gravity"},
            config={"configurable": {"thread_id": "test-e2e-2"}},
        )
        assert result["answer"] == "Gravity is a natural force."
        mocks["retriever"].invoke.assert_not_called()


class TestMemoryFlow:
    def test_memory_flow_uses_conversation_history(self, mock_all_services):
        mocks = mock_all_services
        mocks["supervisor"].invoke.return_value = "education"
        mocks["router"].invoke.return_value = "memory"
        mocks["answer_chain"].invoke.return_value = "You asked about gravity earlier."

        from workflow import app

        result = app.invoke(
            {"question": "What did you say earlier?"},
            config={"configurable": {"thread_id": "test-e2e-3"}},
        )
        assert result["answer"] == "You asked about gravity earlier."
        mocks["retriever"].invoke.assert_not_called()


class TestMathFlow:
    def test_math_expression_evaluation(self, mock_all_services):
        mocks = mock_all_services
        mocks["supervisor"].invoke.return_value = "math"
        mocks["expression_extractor"].invoke.return_value = MagicMock(
            expression="12 * 5"
        )
        mocks["answer_chain"].invoke.return_value = "12 times 5 equals 60."

        from workflow import app

        result = app.invoke(
            {"question": "What is 12 * 5?"},
            config={"configurable": {"thread_id": "test-e2e-4"}},
        )
        assert result["answer"] == "12 times 5 equals 60."
        assert result["agent"] == "math"
