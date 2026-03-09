"""Integration tests for ingestion node — workflow/nodes/ingestion.py."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open

import pytest
from tests.conftest import make_pipeline_state

FIXTURES = Path(__file__).parent.parent / "fixtures"


def _load_fixture(name: str):
    """Load a JSON fixture file."""
    with open(FIXTURES / name) as f:
        return json.load(f)


def _load_text_fixture(name: str) -> str:
    """Load a text fixture file."""
    return (FIXTURES / name).read_text()


def _make_mock_dataset(ds_dict: dict) -> MagicMock:
    """Build a MagicMock that mimics a HF DatasetInfo object."""
    mock = MagicMock()
    mock.id = ds_dict["id"]
    mock.downloads = ds_dict.get("downloads", 0)
    mock.likes = ds_dict.get("likes", 0)
    mock.description = ds_dict.get("description", "")
    return mock


class TestIngestionWithPresetIds:
    """When dataset_ids are already in state, skip listing and just fetch cards."""

    def test_fetches_cards_for_given_ids(self, patch_deps, tmp_path):
        card_text = _load_text_fixture("mock_dataset_card.md")
        readme_file = tmp_path / "README.md"
        readme_file.write_text(card_text)
        patch_deps.hf_client.hf_hub_download.return_value = str(readme_file)

        from workflow.nodes.ingestion import _ingest

        state = make_pipeline_state(
            dataset_ids=["databricks/databricks-dolly-15k"]
        )
        result = _ingest(state)

        assert result["dataset_ids"] == ["databricks/databricks-dolly-15k"]
        assert "databricks/databricks-dolly-15k" in result["raw_cards"]
        assert "Databricks Dolly" in result["raw_cards"]["databricks/databricks-dolly-15k"]
        assert result["stage"] == "ingestion_complete"

    def test_handles_failed_card_gracefully(self, patch_deps):
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("Download failed")

        from workflow.nodes.ingestion import _ingest

        state = make_pipeline_state(dataset_ids=["fake/dataset"])
        result = _ingest(state)

        # Node catches per-dataset errors → raw_cards should be empty for failed dataset
        assert "fake/dataset" not in result["raw_cards"]
        assert result["stage"] == "ingestion_complete"


class TestIngestionWithListing:
    """When no dataset_ids in state, fetch IDs from the HF API."""

    def test_lists_datasets_from_hf_api(self, patch_deps, tmp_path):
        fixture = _load_fixture("hf_dataset_list.json")
        mock_datasets = [_make_mock_dataset(d) for d in fixture]
        patch_deps.hf_client.list_datasets.return_value = mock_datasets

        card_text = _load_text_fixture("mock_dataset_card.md")
        readme_file = tmp_path / "README.md"
        readme_file.write_text(card_text)
        patch_deps.hf_client.hf_hub_download.return_value = str(readme_file)

        with patch("workflow.nodes.ingestion.settings") as mock_settings:
            mock_settings.ingestion_batch_size = 3
            from workflow.nodes.ingestion import _ingest

            result = _ingest(make_pipeline_state())

        assert len(result["dataset_ids"]) == 3
        assert result["dataset_ids"][0] == "databricks/databricks-dolly-15k"
        assert len(result["raw_cards"]) == 3

    def test_aggregates_all_dataset_ids(self, patch_deps, tmp_path):
        fixture = _load_fixture("hf_dataset_list.json")
        mock_datasets = [_make_mock_dataset(d) for d in fixture]
        patch_deps.hf_client.list_datasets.return_value = mock_datasets

        readme_file = tmp_path / "README.md"
        readme_file.write_text("Mock card")
        patch_deps.hf_client.hf_hub_download.return_value = str(readme_file)

        with patch("workflow.nodes.ingestion.settings") as mock_settings:
            mock_settings.ingestion_batch_size = 50
            from workflow.nodes.ingestion import _ingest

            result = _ingest(make_pipeline_state())

        expected_ids = [d["id"] for d in fixture]
        assert result["dataset_ids"] == expected_ids


class TestIngestionRetryOnFailure:
    """Verify tenacity retry behaviour on API failures."""

    def test_retries_on_api_error(self, patch_deps, tmp_path):
        from workflow.nodes.ingestion import _fetch_card

        readme_file = tmp_path / "README.md"
        readme_file.write_text("Success after retry")

        patch_deps.hf_client.hf_hub_download.side_effect = [
            Exception("429 Too Many Requests"),
            Exception("429 Too Many Requests"),
            str(readme_file),
        ]

        result = _fetch_card(patch_deps.hf_client, "test/dataset")

        assert result == "Success after retry"
        assert patch_deps.hf_client.hf_hub_download.call_count == 3

    def test_raises_after_max_retries(self, patch_deps):
        from workflow.nodes.ingestion import _fetch_card

        patch_deps.hf_client.hf_hub_download.side_effect = Exception("Server error")

        with pytest.raises(Exception, match="Server error"):
            _fetch_card(patch_deps.hf_client, "test/dataset")
