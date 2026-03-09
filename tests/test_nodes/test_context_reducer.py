"""Integration tests for context reducer node — workflow/nodes/context_reducer.py."""

from unittest.mock import patch
from tests.conftest import make_pipeline_state


class TestContextReducerSanitisation:
    """Verify stripping of dangerous/noisy content."""

    def test_strips_base64_images(self):
        text = "Some text\n![img](data:image/png;base64,iVBORw0KGgoAAAANSUhEU...)\nMore text"
        state = make_pipeline_state(
            raw_cards={"test/dataset": text}
        )

        from workflow.nodes.context_reducer import _reduce_context

        result = _reduce_context(state)

        cleaned = result["cleaned_cards"]["test/dataset"]
        assert "base64" not in cleaned
        assert "iVBORw0KGgo" not in cleaned
        assert "[image removed]" in cleaned

    def test_strips_noisy_html_tags(self):
        text = "Keep this <details><summary>Noise</summary>Hidden</details> and this\n<script>alert('bad')</script>"
        state = make_pipeline_state(
            raw_cards={"test/dataset": text}
        )

        from workflow.nodes.context_reducer import _reduce_context

        result = _reduce_context(state)

        cleaned = result["cleaned_cards"]["test/dataset"]
        assert "<details>" not in cleaned
        assert "<script>" not in cleaned
        assert "Keep this" in cleaned
        assert "and this" in cleaned

    def test_processes_multiple_cards(self):
        state = make_pipeline_state(
            raw_cards={
                "dataset/a": "Card A content",
                "dataset/b": "Card B content",
            }
        )

        from workflow.nodes.context_reducer import _reduce_context

        result = _reduce_context(state)

        assert len(result["cleaned_cards"]) == 2
        assert "dataset/a" in result["cleaned_cards"]
        assert "dataset/b" in result["cleaned_cards"]
        assert result["stage"] == "context_reduction_complete"
