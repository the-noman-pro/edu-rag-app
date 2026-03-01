"""Integration tests for math solver node — workflow/nodes/math_solver.py."""

from unittest.mock import MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage
from tests.conftest import make_state


class TestMathSolverNode:
    def test_evaluates_simple_expression(self, patch_deps):
        mock_extractor = MagicMock()
        mock_extractor.invoke.return_value = MagicMock(expression="12 * 5")
        patch_deps.answer_chain.invoke.return_value = "12 times 5 equals 60."
        with patch("infrastructure.llm.chains.expression_extractor", mock_extractor):
            from workflow.nodes.math_solver import _math_solve

            result = _math_solve(make_state(question="What is 12 * 5?"))
        assert result["answer"] == "12 times 5 equals 60."
        assert isinstance(result["messages"][0], HumanMessage)

    def test_handles_invalid_expression(self, patch_deps):
        mock_extractor = MagicMock()
        mock_extractor.invoke.return_value = MagicMock(expression="sqrt(144)")
        patch_deps.answer_chain.invoke.return_value = "Sorry, I couldn't compute that."
        with patch("infrastructure.llm.chains.expression_extractor", mock_extractor):
            from workflow.nodes.math_solver import _math_solve

            result = _math_solve(make_state(question="What is sqrt(144)?"))
        assert "answer" in result

    def test_passes_result_to_answer_chain(self, patch_deps):
        mock_extractor = MagicMock()
        mock_extractor.invoke.return_value = MagicMock(expression="2 + 3")
        patch_deps.answer_chain.invoke.return_value = "2 plus 3 is 5."
        with patch("infrastructure.llm.chains.expression_extractor", mock_extractor):
            from workflow.nodes.math_solver import _math_solve

            _math_solve(make_state(question="What is 2+3?"))
        call_args = patch_deps.answer_chain.invoke.call_args[0][0]
        assert "2 + 3" in call_args["question"]
        assert "5" in call_args["question"]
