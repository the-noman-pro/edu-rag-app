"""Integration tests for lineage fetcher node — workflow/nodes/lineage_fetcher.py."""

import json
from pathlib import Path
from unittest.mock import MagicMock

from tests.conftest import make_pipeline_state

FIXTURES = Path(__file__).parent.parent / "fixtures"


def _load_fixture(name: str):
    """Load a JSON fixture file."""
    with open(FIXTURES / name) as f:
        return json.load(f)


def _make_mock_model(model_dict: dict) -> MagicMock:
    """Build a MagicMock that mimics a HF ModelInfo object."""
    mock = MagicMock()
    mock.id = model_dict["id"]
    mock.author = model_dict.get("author", "")
    mock.pipeline_tag = model_dict.get("pipeline_tag", "")
    mock.likes = model_dict.get("likes", 0)
    mock.downloads = model_dict.get("downloads", 0)
    mock.library_name = model_dict.get("library_name", "")
    mock.tags = model_dict.get("tags", [])
    mock.created_at = None
    mock.gated = False
    # Deep info attributes
    mock.config = model_dict.get("config", {})
    mock.card_data = model_dict.get("card_data", {})
    mock.safetensors = None
    mock.siblings = []
    return mock


class TestLineageFetcherMapping:
    """Verify dataset-to-model mapping from HF API."""

    def test_maps_models_to_dataset(self, patch_deps):
        fixture = _load_fixture("hf_model_list.json")
        mock_models = [_make_mock_model(m) for m in fixture]
        patch_deps.hf_client.list_models.return_value = mock_models
        
        # Mock model_info to return the same mock object
        patch_deps.hf_client.model_info.side_effect = lambda model_id: next(m for m in mock_models if m.id == model_id)
        
        # Mock hf_hub_download to return a dummy file path
        import tempfile
        import os
        temp_dir = tempfile.gettempdir()
        dummy_readme = os.path.join(temp_dir, "README.md")
        with open(dummy_readme, "w") as f:
            f.write("Dummy README")
        patch_deps.hf_client.hf_hub_download.return_value = dummy_readme
        
        # Mock the extractor chain
        mock_profile = MagicMock()
        mock_profile.model_dump.return_value = {"description": "A test model"}
        patch_deps.model_extractor_chain.invoke.return_value = mock_profile

        from workflow.nodes.lineage_fetcher import _fetch_lineage

        state = make_pipeline_state(
            dataset_ids=["databricks/databricks-dolly-15k"]
        )
        result = _fetch_lineage(state)

        links = result["model_links"]["databricks/databricks-dolly-15k"]
        assert len(links) == 2
        assert links[0]["model_id"] == "meta-llama/Llama-2-7b-hf"
        assert links[0]["author"] == "meta-llama"
        assert links[0]["summary"] == "A test model"
        assert links[1]["model_id"] == "mistralai/Mistral-7B-v0.1"
        assert result["stage"] == "lineage_complete"

    def test_handles_multiple_datasets(self, patch_deps):
        mock_model = _make_mock_model({"id": "some/model", "author": "author"})
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        
        # Mock missing README
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_lineage

        state = make_pipeline_state(
            dataset_ids=["dataset/a", "dataset/b"]
        )
        result = _fetch_lineage(state)

        assert len(result["model_links"]) == 2
        assert "dataset/a" in result["model_links"]
        assert "dataset/b" in result["model_links"]
        # Summary should be empty since README failed
        assert result["model_links"]["dataset/a"][0]["summary"] == ""
        assert patch_deps.hf_client.list_models.call_count == 2

    def test_empty_models_returns_empty_list(self, patch_deps):
        patch_deps.hf_client.list_models.return_value = []

        from workflow.nodes.lineage_fetcher import _fetch_lineage

        state = make_pipeline_state(dataset_ids=["orphan/dataset"])
        result = _fetch_lineage(state)

        assert result["model_links"]["orphan/dataset"] == []

    def test_passes_correct_filter_to_api(self, patch_deps):
        patch_deps.hf_client.list_models.return_value = []

        from workflow.nodes.lineage_fetcher import _fetch_lineage

        state = make_pipeline_state(
            dataset_ids=["databricks/databricks-dolly-15k"]
        )
        _fetch_lineage(state)

        patch_deps.hf_client.list_models.assert_called_once_with(
            filter="dataset:databricks/databricks-dolly-15k",
            limit=10,
            sort="downloads",
            direction=-1,
        )


class TestLineageFetcherErrorHandling:
    def test_handles_api_error_gracefully(self, patch_deps):
        patch_deps.hf_client.list_models.side_effect = Exception("API down")

        from workflow.nodes.lineage_fetcher import _fetch_lineage

        state = make_pipeline_state(dataset_ids=["test/dataset"])
        result = _fetch_lineage(state)

        # Should not crash — returns empty list for failed dataset
        assert result["model_links"]["test/dataset"] == []
        assert result["stage"] == "lineage_complete"


class TestMetadataExtraction:
    """Verify extraction of license, languages, architecture, base_model from model_info."""

    def test_extracts_license_from_tags(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": ["transformers", "license:apache-2.0", "en"],
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["license"] == "apache-2.0"

    def test_extracts_languages_from_tags(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": ["transformers", "en", "fr", "license:mit"],
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        langs = json.loads(result[0]["languages"])
        assert "en" in langs
        assert "fr" in langs

    def test_extracts_languages_from_card_data(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": ["transformers"],
            "card_data": {"language": ["zh", "ja"]},
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        langs = json.loads(result[0]["languages"])
        assert "zh" in langs
        assert "ja" in langs

    def test_extracts_architecture_from_config(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": [],
            "config": {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"]},
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        # architecture should be the full class name from architectures list
        assert result[0]["architecture"] == "GPT2LMHeadModel"
        # model_type should be the family name from config.model_type
        assert result[0]["model_type"] == "gpt2"

    def test_architecture_falls_back_to_architectures_list(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": [],
            "config": {"architectures": ["LlamaForCausalLM"]},
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["architecture"] == "LlamaForCausalLM"
        assert result[0]["model_type"] == ""

    def test_extracts_base_model_from_tags(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": ["base_model:meta-llama/Llama-2-7b-hf", "transformers"],
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["base_model"] == "meta-llama/Llama-2-7b-hf"

    def test_fallback_has_default_new_fields(self, patch_deps):
        """When model_info fails, fallback dict should include new fields with defaults."""
        mock_model = _make_mock_model({"id": "org/model", "author": "org"})
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.side_effect = Exception("API error")
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["license"] is None
        assert result[0]["languages"] == "[]"
        assert result[0]["architecture"] == ""
        assert result[0]["base_model"] is None
        assert result[0]["model_type"] == ""
        assert result[0]["datasets"] == "[]"


class TestUsedStorageExtraction:
    """Verify disk_size_bytes uses usedStorage first, falls back to sibling sum."""

    def test_uses_used_storage_when_available(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": [],
        })
        mock_model.usedStorage = 5_000_000_000
        # Also provide siblings — should be ignored when usedStorage exists
        sibling = MagicMock()
        sibling.size = 1_000_000
        mock_model.siblings = [sibling]
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["disk_size_bytes"] == 5_000_000_000

    def test_falls_back_to_sibling_sum_when_no_used_storage(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": [],
        })
        mock_model.usedStorage = None
        sibling1 = MagicMock()
        sibling1.size = 2_000_000
        sibling2 = MagicMock()
        sibling2.size = 3_000_000
        mock_model.siblings = [sibling1, sibling2]
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["disk_size_bytes"] == 5_000_000

    def test_disk_size_none_when_no_storage_data(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": [],
        })
        mock_model.usedStorage = None
        mock_model.siblings = []
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["disk_size_bytes"] is None


class TestPipelineTagFallback:
    """Verify pipeline_tag falls back to transformers_info.pipeline_tag."""

    def test_uses_direct_pipeline_tag_when_available(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": [],
            "pipeline_tag": "text-generation",
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["pipeline_tag"] == "text-generation"

    def test_falls_back_to_transformers_info_pipeline_tag(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": [],
            "pipeline_tag": "",
        })
        mock_model.transformers_info = {"pipeline_tag": "fill-mask"}
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["pipeline_tag"] == "fill-mask"

    def test_pipeline_tag_empty_when_both_missing(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": [],
            "pipeline_tag": "",
        })
        mock_model.transformers_info = None
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["pipeline_tag"] == ""


class TestDatasetsExtraction:
    """Verify extraction of training datasets from tags and card_data."""

    def test_extracts_datasets_from_tags(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": ["dataset:squad", "dataset:squad_v2", "transformers"],
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        datasets = json.loads(result[0]["datasets"])
        assert "squad" in datasets
        assert "squad_v2" in datasets

    def test_extracts_datasets_from_card_data(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": ["transformers"],
            "card_data": {"datasets": ["imagenet", "coco"]},
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        datasets = json.loads(result[0]["datasets"])
        assert "imagenet" in datasets
        assert "coco" in datasets

    def test_merges_tag_and_card_data_datasets_without_duplicates(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": ["dataset:squad", "transformers"],
            "card_data": {"datasets": ["squad", "wmt16"]},
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        datasets = json.loads(result[0]["datasets"])
        assert datasets.count("squad") == 1
        assert "wmt16" in datasets
        assert len(datasets) == 2

    def test_empty_datasets_when_no_dataset_info(self, patch_deps):
        mock_model = _make_mock_model({
            "id": "org/model",
            "author": "org",
            "tags": ["transformers"],
        })
        patch_deps.hf_client.list_models.return_value = [mock_model]
        patch_deps.hf_client.model_info.return_value = mock_model
        patch_deps.hf_client.hf_hub_download.side_effect = Exception("No README")

        from workflow.nodes.lineage_fetcher import _fetch_models_for_dataset

        result = _fetch_models_for_dataset(patch_deps.hf_client, "test/ds")

        assert result[0]["datasets"] == "[]"
