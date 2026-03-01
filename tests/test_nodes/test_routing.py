"""Integration tests for router and supervisor nodes."""

from unittest.mock import MagicMock, patch
from tests.conftest import make_state


class TestRouterNode:
    def test_returns_search_route(self):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "search"
        with patch("workflow.nodes.router.router_chain", mock_chain):
            from workflow.nodes.router import _route

            result = _route(make_state(question="What is gravity?"))
        assert result == {"route": "search"}

    def test_returns_memory_route(self):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "memory"
        with patch("workflow.nodes.router.router_chain", mock_chain):
            from workflow.nodes.router import _route

            result = _route(make_state(question="Summarize what you just said"))
        assert result == {"route": "memory"}

    def test_passes_question_to_chain(self):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "search"
        with patch("workflow.nodes.router.router_chain", mock_chain):
            from workflow.nodes.router import _route

            _route(make_state(question="Tell me about Mars"))
        mock_chain.invoke.assert_called_once_with({"question": "Tell me about Mars"})


class TestSupervisorNode:
    def test_returns_education_agent(self):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "education"
        with patch("workflow.nodes.supervisor.supervisor_chain", mock_chain):
            from workflow.nodes.supervisor import _supervise

            result = _supervise(make_state(question="What is DNA?"))
        assert result == {"agent": "education"}

    def test_returns_math_agent(self):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "math"
        with patch("workflow.nodes.supervisor.supervisor_chain", mock_chain):
            from workflow.nodes.supervisor import _supervise

            result = _supervise(make_state(question="What is 2+2?"))
        assert result == {"agent": "math"}
