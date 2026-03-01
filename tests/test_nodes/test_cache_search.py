"""Integration tests for cache search node — workflow/nodes/cache_search.py."""

from unittest.mock import MagicMock
from tests.conftest import make_state


class TestCacheSearchNode:
    def test_cache_hit_below_threshold(self, patch_deps):
        mock_doc = MagicMock()
        mock_doc.page_content = "What is photosynthesis?"
        mock_doc.metadata = {"context": "Photosynthesis converts light into energy."}
        patch_deps.vectorstore.similarity_search_with_score.return_value = [
            (mock_doc, 0.05)
        ]
        from workflow.nodes.cache_search import _cache_search

        result = _cache_search(make_state(question="What is photosynthesis?"))
        assert result["cache_hit"] is True
        assert "Photosynthesis" in result["context"]

    def test_cache_miss_above_threshold(self, patch_deps):
        mock_doc = MagicMock()
        mock_doc.page_content = "Something unrelated"
        mock_doc.metadata = {"context": "Unrelated context"}
        patch_deps.vectorstore.similarity_search_with_score.return_value = [
            (mock_doc, 0.9)
        ]
        from workflow.nodes.cache_search import _cache_search

        result = _cache_search(make_state(question="What is gravity?"))
        assert result["cache_hit"] is False

    def test_cache_miss_empty_results(self, patch_deps):
        patch_deps.vectorstore.similarity_search_with_score.return_value = []
        from workflow.nodes.cache_search import _cache_search

        result = _cache_search(make_state(question="Brand new question"))
        assert result["cache_hit"] is False

    def test_cache_hit_uses_metadata_context(self, patch_deps):
        mock_doc = MagicMock()
        mock_doc.page_content = "original cached question"
        mock_doc.metadata = {"context": "Cached Wikipedia article content"}
        patch_deps.vectorstore.similarity_search_with_score.return_value = [
            (mock_doc, 0.01)
        ]
        from workflow.nodes.cache_search import _cache_search

        result = _cache_search(make_state(question="similar question"))
        assert result["context"] == "Cached Wikipedia article content"

    def test_cache_hit_missing_metadata_context(self, patch_deps):
        mock_doc = MagicMock()
        mock_doc.page_content = "cached question"
        mock_doc.metadata = {}
        patch_deps.vectorstore.similarity_search_with_score.return_value = [
            (mock_doc, 0.01)
        ]
        from workflow.nodes.cache_search import _cache_search

        result = _cache_search(make_state(question="another question"))
        assert result["cache_hit"] is True
        assert result["context"] == ""
