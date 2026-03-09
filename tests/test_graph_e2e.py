"""End-to-end tests for the full graph — pipeline and query flows."""

from unittest.mock import MagicMock, patch
import pytest
import workflow.nodes.retrieval  # Ensure module is loaded for @patch

from domain.schemas import ExtractedDatasetProfile, DatasetStructure, Statistics, CreationAndCuration, Considerations


def _make_valid_profile():
    return ExtractedDatasetProfile(
        description="An instruction-following dataset.",
        dataset_structure=DatasetStructure(),
        statistics=Statistics(),
        creation_and_curation=CreationAndCuration(),
        considerations=Considerations()
    )


def _make_valid_model_profile():
    from domain.schemas import ExtractedModelProfile
    return ExtractedModelProfile(
        description="A test model.",
        intended_uses=["text generation"],
        limitations=[],
    )


@pytest.fixture
def mock_all_services(tmp_path):
    """Patch all external services at the correct module namespaces."""
    from tests.conftest import MockDeps

    # Create a temp README file for ingestion
    readme_file = tmp_path / "README.md"
    readme_file.write_text("# Mock Dataset Card\nSome content about the dataset.")

    md = MockDeps(
        llm=MagicMock(name="mock_llm"),
        hf_client=MagicMock(name="mock_hf_client"),
        vectorstore=MagicMock(name="mock_vectorstore"),
        embeddings=MagicMock(name="mock_embeddings"),
        db_connection=MagicMock(name="mock_db_connection"),
        data_extractor_chain=MagicMock(name="mock_data_extractor_chain"),
        model_extractor_chain=MagicMock(name="mock_model_extractor_chain"),
        query_translator_chain=MagicMock(name="mock_query_translator_chain"),
        reranker_chain=MagicMock(name="mock_reranker_chain"),
    )

    # Embeddings must return a real list (LangGraph serializes state via msgpack)
    md.embeddings.embed_query.return_value = [0.0] * 3072

    # Configure mocks for pipeline flow
    mock_dataset = MagicMock()
    mock_dataset.id = "databricks/databricks-dolly-15k"
    md.hf_client.list_datasets.return_value = [mock_dataset]
    md.hf_client.hf_hub_download.return_value = str(readme_file)

    # Profiler returns valid DatasetProfile
    md.data_extractor_chain.invoke.return_value = _make_valid_profile()

    # Lineage returns mock models
    mock_model = MagicMock()
    mock_model.id = "meta-llama/Llama-2-7b-hf"
    mock_model.author = "meta-llama"
    mock_model.pipeline_tag = "text-generation"
    mock_model.likes = 5000
    mock_model.downloads = 10000
    mock_model.library_name = "transformers"
    mock_model.tags = []
    mock_model.created_at = None
    mock_model.gated = False
    # Attributes accessed by _fetch_models_for_dataset (must be serializable)
    mock_model.safetensors = None
    mock_model.siblings = None
    mock_model.config = {}
    mock_model.card_data = {}
    mock_model.usedStorage = None
    mock_model.transformers_info = None
    
    md.hf_client.list_models.return_value = [mock_model]
    md.hf_client.model_info.return_value = mock_model
    
    mock_model_profile = MagicMock()
    mock_model_profile.model_dump.return_value = _make_valid_model_profile().model_dump()
    md.model_extractor_chain.invoke.return_value = mock_model_profile

    # Mock dataset_info for ingestion's _persist_dataset
    mock_ds_info = MagicMock()
    mock_ds_info.tags = []
    mock_ds_info.card_data = None
    mock_ds_info.downloads = 100
    mock_ds_info.likes = 10
    mock_ds_info.author = "databricks"
    mock_ds_info.created_at = None
    mock_ds_info.gated = False
    md.hf_client.dataset_info.return_value = mock_ds_info

    with (
        patch("workflow.dependencies.get_deps", return_value=md),
        patch("workflow.nodes.ingestion.settings") as mock_ingestion_settings,
        patch("workflow.nodes.ingestion._persist_dataset"),
        patch("workflow.nodes.data_extractor._persist_extraction"),
        patch("workflow.nodes.lineage_fetcher._persist_lineage"),
    ):
        mock_ingestion_settings.ingestion_batch_size = 1
        mock_ingestion_settings.context_token_limit = 4000
        yield md


class TestPipelineFlow:
    """E2E: START → ingestion → context_reducer → semantic_profiler → lineage_fetcher → END"""

    def test_full_pipeline_flow(self, mock_all_services):
        from workflow import get_app

        app = get_app()
        result = app.invoke(
            {"dataset_ids": []},
            config={"configurable": {"thread_id": "test-pipeline-1"}},
        )

        assert result["stage"] == "lineage_complete"
        assert len(result["dataset_ids"]) == 1
        assert "databricks/databricks-dolly-15k" in result["raw_cards"]
        assert "databricks/databricks-dolly-15k" in result["cleaned_cards"]
        assert "databricks/databricks-dolly-15k" in result["profiles"]
        assert "databricks/databricks-dolly-15k" in result["model_links"]

    def test_pipeline_profiles_have_correct_schema(self, mock_all_services):
        from workflow import get_app

        app = get_app()
        result = app.invoke(
            {"dataset_ids": []},
            config={"configurable": {"thread_id": "test-pipeline-2"}},
        )

        profile = result["profiles"]["databricks/databricks-dolly-15k"]
        assert profile["description"] == "An instruction-following dataset."

    def test_pipeline_lineage_has_models(self, mock_all_services):
        from workflow import get_app

        app = get_app()
        result = app.invoke(
            {"dataset_ids": []},
            config={"configurable": {"thread_id": "test-pipeline-3"}},
        )

        models = result["model_links"]["databricks/databricks-dolly-15k"]
        assert len(models) == 1
        assert models[0]["model_id"] == "meta-llama/Llama-2-7b-hf"


class TestQueryFlow:
    """E2E: START → retrieval → END"""

    @patch("workflow.nodes.retrieval._pre_filter")
    def test_query_flow_returns_results(self, mock_prefilter, mock_all_services):
        from domain.schemas import StructuredQuery

        # Configure query translator to return a valid StructuredQuery
        mock_all_services.query_translator_chain.invoke.return_value = StructuredQuery(
            semantic_query="best medical dataset for QA",
            task=None, language=None, license=None, author=None,
            data_format=None, modality=None, size_category=None, gated=None,
            min_disk_size_bytes=None, min_disk_size_kb=None,
            min_disk_size_mb=None, min_disk_size_gb=None, min_disk_size_tb=None,
            max_disk_size_bytes=None, max_disk_size_kb=None,
            max_disk_size_mb=None, max_disk_size_gb=None, max_disk_size_tb=None,
            min_downloads=None, min_likes=None,
        )

        # Pre-filter returns a real candidate so hybrid search can rank it
        mock_prefilter.return_value = [
            {
                "db_id": 1,
                "hf_id": "med/qa",
                "name": "qa",
                "summary": "Medical QA dataset",
                "task_categories": "[]",
                "languages": "[]",
                "license": "",
                "downloads": 100,
                "likes": 10,
                "disk_size_bytes": None,
            }
        ]

        mock_doc = MagicMock()
        mock_doc.page_content = "Medical QA dataset"
        mock_doc.metadata = {
            "hf_id": "med/qa",
        }
        mock_all_services.vectorstore.similarity_search.return_value = [mock_doc]

        from workflow import get_app

        app = get_app()
        result = app.invoke(
            {"query": "best medical dataset for QA?"},
            config={"configurable": {"thread_id": "test-query-1"}},
        )

        assert result["stage"] == "retrieval_complete"
        assert len(result["results"]) == 1
        assert result["results"][0]["hf_id"] == "med/qa"
