"""Integration tests for data extractor node — workflow/nodes/data_extractor.py."""

from unittest.mock import MagicMock
import pytest

from tests.conftest import make_pipeline_state
from domain.schemas import ExtractedDatasetProfile, DatasetStructure, Statistics, CreationAndCuration, Considerations


def _make_valid_profile() -> ExtractedDatasetProfile:
    """Create a valid ExtractedDatasetProfile for testing."""
    return ExtractedDatasetProfile(
        description="A large instruction-following dataset for fine-tuning LLMs.",
        dataset_structure=DatasetStructure(),
        statistics=Statistics(),
        creation_and_curation=CreationAndCuration(),
        considerations=Considerations()
    )


class TestDataExtractorHappyPath:
    def test_profiles_single_card(self, patch_deps):
        mock_profile = _make_valid_profile()
        patch_deps.data_extractor_chain.invoke.return_value = mock_profile

        from workflow.nodes.data_extractor import _extract

        state = make_pipeline_state(
            cleaned_cards={"test/dataset": "This is a clean card."}
        )
        result = _extract(state)

        assert "test/dataset" in result["profiles"]
        profile_dict = result["profiles"]["test/dataset"]
        assert profile_dict["description"] == "A large instruction-following dataset for fine-tuning LLMs."
        assert result["stage"] == "data_extraction_complete"

    def test_profiles_multiple_cards(self, patch_deps):
        mock_profile = _make_valid_profile()
        patch_deps.data_extractor_chain.invoke.return_value = mock_profile

        from workflow.nodes.data_extractor import _extract

        state = make_pipeline_state(
            cleaned_cards={
                "dataset/a": "Card A",
                "dataset/b": "Card B",
                "dataset/c": "Card C",
            }
        )
        result = _extract(state)

        assert len(result["profiles"]) == 3
        assert patch_deps.data_extractor_chain.invoke.call_count == 3

    def test_passes_card_text_to_chain(self, patch_deps):
        mock_profile = _make_valid_profile()
        patch_deps.data_extractor_chain.invoke.return_value = mock_profile

        from workflow.nodes.data_extractor import _extract

        state = make_pipeline_state(
            cleaned_cards={"test/dataset": "Specific card content"}
        )
        _extract(state)

        patch_deps.data_extractor_chain.invoke.assert_called_once_with(
            {"card_text": "Specific card content"}
        )


class TestDataExtractorValidation:
    def test_handles_invalid_llm_response_gracefully(self, patch_deps):
        """If the LLM returns invalid output, the node catches the error."""
        patch_deps.data_extractor_chain.invoke.side_effect = ValueError(
            "Invalid Output"
        )

        from workflow.nodes.data_extractor import _extract

        state = make_pipeline_state(
            cleaned_cards={"test/dataset": "Some card text"}
        )
        result = _extract(state)

        # Should NOT crash — error is caught per-dataset
        assert "test/dataset" not in result["profiles"]
        assert result["stage"] == "data_extraction_complete"
