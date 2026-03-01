"""Integration tests for generator node — workflow/nodes/generator.py."""

from unittest.mock import patch
from langchain_core.messages import HumanMessage, AIMessage
from tests.conftest import make_state


class TestGeneratorNode:
    def test_generates_answer_from_context(self, patch_deps):
        patch_deps.answer_chain.invoke.return_value = (
            "Photosynthesis converts light to energy."
        )
        from workflow.nodes.generator import _generate

        state = make_state(
            question="What is photosynthesis?",
            context="Photosynthesis is a process used by plants.",
        )
        result = _generate(state)
        assert result["answer"] == "Photosynthesis converts light to energy."
        assert isinstance(result["messages"][0], HumanMessage)
        assert isinstance(result["messages"][1], AIMessage)

    def test_passes_context_and_messages_to_chain(self, patch_deps):
        patch_deps.answer_chain.invoke.return_value = "Answer"
        from workflow.nodes.generator import _generate

        state = make_state(
            question="Explain gravity",
            context="Gravity is a fundamental force.",
            messages=[HumanMessage(content="previous")],
        )
        _generate(state)
        call_args = patch_deps.answer_chain.invoke.call_args[0][0]
        assert call_args["question"] == "Explain gravity"
        assert call_args["context"] == "Gravity is a fundamental force."

    def test_handles_empty_context(self, patch_deps):
        patch_deps.answer_chain.invoke.return_value = "I'll use my memory."
        from workflow.nodes.generator import _generate

        result = _generate(make_state(question="Summarize", context=""))
        assert result["answer"] == "I'll use my memory."
