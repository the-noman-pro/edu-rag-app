"""Integration tests for retriever node — workflow/nodes/retriever.py."""

from unittest.mock import MagicMock, patch
import pytest
from tests.conftest import make_state


class TestRetrieverNode:
    def test_retrieves_context_from_wikipedia(self, patch_deps):
        mock_extractor = MagicMock()
        mock_extractor.invoke.return_value = MagicMock(topic="Photosynthesis")
        mock_doc = MagicMock()
        mock_doc.page_content = "Photosynthesis is a process used by plants."
        patch_deps.retriever.invoke.return_value = [mock_doc]
        patch_deps.embeddings.embed_documents.return_value = [[0.1, 0.2, 0.3]]
        mock_collection = MagicMock()
        patch_deps.vectorstore._collection = mock_collection

        with patch("infrastructure.llm.chains.topic_extractor", mock_extractor):
            from workflow.nodes.retriever import _retrieve

            result = _retrieve(make_state(question="What is photosynthesis?"))

        assert "context" in result
        assert "Photosynthesis" in result["context"]
        mock_collection.add.assert_called_once()

    def test_handles_empty_wikipedia_results(self, patch_deps):
        mock_extractor = MagicMock()
        mock_extractor.invoke.return_value = MagicMock(topic="xyznonexistent")
        patch_deps.retriever.invoke.return_value = []
        patch_deps.embeddings.embed_documents.return_value = [[0.0]]
        patch_deps.vectorstore._collection = MagicMock()

        with patch("infrastructure.llm.chains.topic_extractor", mock_extractor):
            from workflow.nodes.retriever import _retrieve

            result = _retrieve(make_state(question="Tell me about xyznonexistent"))

        assert result["context"] == ""

    def test_caches_question_in_chroma(self, patch_deps):
        mock_extractor = MagicMock()
        mock_extractor.invoke.return_value = MagicMock(topic="Gravity")
        mock_doc = MagicMock(page_content="Gravity is a force.")
        patch_deps.retriever.invoke.return_value = [mock_doc]
        patch_deps.embeddings.embed_documents.return_value = [[0.5, 0.6]]
        mock_collection = MagicMock()
        patch_deps.vectorstore._collection = mock_collection

        with patch("infrastructure.llm.chains.topic_extractor", mock_extractor):
            from workflow.nodes.retriever import _retrieve

            _retrieve(make_state(question="What is gravity?"))

        call_kwargs = mock_collection.add.call_args
        assert call_kwargs[1]["documents"] == ["What is gravity?"]
        assert "context" in call_kwargs[1]["metadatas"][0]
