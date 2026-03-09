"""Tests for the advanced retrieval pipeline — workflow/nodes/retrieval.py.

Tests each step of the 5-step pipeline:
1. Query Translation (LLM → StructuredQuery)
2. Pre-Filtering (SQL WHERE on enums)
3. Hybrid Search (Dense + BM25 + RRF)
4. Re-ranking (LLM cross-encoder)
5. Model Mapping (SQL JOIN)
"""

import json
from unittest.mock import MagicMock, patch

from tests.conftest import make_query_state

from domain.schemas import StructuredQuery, ModelStructuredQuery


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_structured_query(**overrides) -> StructuredQuery:
    """Build a StructuredQuery with all fields defaulting to None."""
    defaults = {
        "semantic_query": "test query",
        "task": None,
        "language": None,
        "license": None,
        "author": None,
        "data_format": None,
        "modality": None,
        "size_category": None,
        "gated": None,
        "min_disk_size_bytes": None,
        "min_disk_size_kb": None,
        "min_disk_size_mb": None,
        "min_disk_size_gb": None,
        "min_disk_size_tb": None,
        "max_disk_size_bytes": None,
        "max_disk_size_kb": None,
        "max_disk_size_mb": None,
        "max_disk_size_gb": None,
        "max_disk_size_tb": None,
        "min_downloads": None,
        "min_likes": None,
    }
    defaults.update(overrides)
    return StructuredQuery(**defaults)


def _make_model_structured_query(**overrides) -> ModelStructuredQuery:
    """Build a ModelStructuredQuery with all fields defaulting to None."""
    defaults = {
        "semantic_query": "test query",
        "task": None,
        "architecture": None,
        "author": None,
        "library_name": None,
        "license": None,
        "language": None,
        "base_model": None,
        "name": None,
        "model_type": None,
        "dataset_name": None,
        "is_gated": None,
        "min_downloads": None,
        "min_likes": None,
        "min_disk_size_bytes": None,
        "min_disk_size_kb": None,
        "min_disk_size_mb": None,
        "min_disk_size_gb": None,
        "min_disk_size_tb": None,
        "max_disk_size_bytes": None,
        "max_disk_size_kb": None,
        "max_disk_size_mb": None,
        "max_disk_size_gb": None,
        "max_disk_size_tb": None,
        "min_parameters": None,
        "max_parameters": None,
    }
    defaults.update(overrides)
    return ModelStructuredQuery(**defaults)


# ===================================================================
# Step 1: Query Translation
# ===================================================================


class TestQueryTranslation:
    """Step 1: LLM extracts StructuredQuery from natural language."""

    def test_translates_domain_and_task(self, patch_deps):
        structured = _make_structured_query(
            semantic_query="datasets for fine-tuning",
            task="text-generation",
        )
        patch_deps.query_translator_chain.invoke.return_value = structured
        patch_deps.vectorstore.similarity_search.return_value = []

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "Find high-quality medical datasets for causal LM", target="dataset")

        assert result.task == "text-generation"
        assert result.semantic_query == "datasets for fine-tuning"
        assert result.language is None

    def test_fallback_on_translation_failure(self, patch_deps):
        patch_deps.query_translator_chain.invoke.side_effect = Exception("LLM error")

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "some raw query", target="dataset")

        assert result.semantic_query == "some raw query"
        assert result.task is None
        assert result.language is None
        # All new fields should also be None in fallback
        assert result.license is None
        assert result.author is None
        assert result.data_format is None
        assert result.modality is None
        assert result.size_category is None
        assert result.gated is None
        assert result.min_disk_size_bytes is None
        assert result.max_disk_size_bytes is None
        assert result.min_disk_size_kb is None
        assert result.max_disk_size_kb is None
        assert result.min_disk_size_mb is None
        assert result.max_disk_size_mb is None
        assert result.min_disk_size_gb is None
        assert result.max_disk_size_gb is None
        assert result.min_disk_size_tb is None
        assert result.max_disk_size_tb is None
        assert result.min_downloads is None
        assert result.min_likes is None

    def test_no_filters_for_generic_query(self, patch_deps):
        structured = _make_structured_query(
            semantic_query="available datasets",
        )
        patch_deps.query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "What datasets are available?", target="dataset")

        assert result.task is None
        assert result.language is None
        assert result.license is None
        assert result.min_disk_size_bytes is None
        assert result.min_downloads is None
        assert result.min_likes is None

    def test_extracts_language_from_query(self, patch_deps):
        structured = _make_structured_query(
            semantic_query="text classification datasets",
            task="text-classification",
            language="Chinese",
        )
        patch_deps.query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "Chinese text classification datasets", target="dataset")

        assert result.task == "text-classification"
        assert result.language == "Chinese"

    def test_extracts_size_filter(self, patch_deps):
        """User asks for datasets 'larger than 5GB' → min_disk_size_gb populated."""
        structured = _make_structured_query(
            semantic_query="datasets for training",
            min_disk_size_gb=5,
        )
        patch_deps.query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "Find datasets larger than 5GB for training", target="dataset")

        assert result.min_disk_size_gb == 5
        assert result.min_disk_size_bytes is None
        assert result.max_disk_size_bytes is None

    def test_extracts_license_filter(self, patch_deps):
        """User asks for MIT licensed datasets → license populated."""
        structured = _make_structured_query(
            semantic_query="image datasets",
            license="mit",
            modality="image",
        )
        patch_deps.query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "MIT licensed image datasets", target="dataset")

        assert result.license == "mit"
        assert result.modality == "image"

    def test_extracts_popularity_filter(self, patch_deps):
        """User asks for 'popular' datasets → min_downloads populated."""
        structured = _make_structured_query(
            semantic_query="NLP datasets",
            min_downloads=5000,
        )
        patch_deps.query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "Popular NLP datasets", target="dataset")

        assert result.min_downloads == 5000

    def test_vague_size_maps_to_default(self, patch_deps):
        """User says 'large' without a number → LLM infers 1GB default."""
        structured = _make_structured_query(
            semantic_query="text datasets",
            min_disk_size_bytes=1073741824,
        )
        patch_deps.query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "Find large text datasets", target="dataset")

        assert result.min_disk_size_bytes == 1073741824

    def test_extracts_author_and_format(self, patch_deps):
        """User asks for datasets by Google in parquet → author + data_format."""
        structured = _make_structured_query(
            semantic_query="question answering datasets",
            author="google",
            data_format="parquet",
            task="question-answering",
        )
        patch_deps.query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "Google question answering datasets in parquet", target="dataset")

        assert result.author == "google"
        assert result.data_format == "parquet"
        assert result.task == "question-answering"

    def test_all_null_for_generic_query(self, patch_deps):
        """A fully generic query should have all filter fields as None."""
        structured = _make_structured_query(
            semantic_query="what datasets exist",
        )
        patch_deps.query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "What datasets exist?", target="dataset")

        # Every filter field should be None
        assert result.task is None
        assert result.language is None
        assert result.license is None
        assert result.author is None
        assert result.data_format is None
        assert result.modality is None
        assert result.size_category is None
        assert result.gated is None
        assert result.min_disk_size_bytes is None
        assert result.max_disk_size_bytes is None
        assert result.min_disk_size_kb is None
        assert result.max_disk_size_kb is None
        assert result.min_disk_size_mb is None
        assert result.max_disk_size_mb is None
        assert result.min_disk_size_gb is None
        assert result.max_disk_size_gb is None
        assert result.min_disk_size_tb is None
        assert result.max_disk_size_tb is None
        assert result.min_downloads is None
        assert result.min_likes is None


# ===================================================================
# Step 3: Hybrid Search (Dense + BM25 + RRF)
# ===================================================================


class TestHybridSearch:
    """Step 3: Dense + BM25 fused via Reciprocal Rank Fusion."""

    def test_bm25_ranks_keyword_matches_higher(self, patch_deps):
        from workflow.nodes.retrieval import _sparse_rank

        candidates = [
            {"hf_id": "a/biology", "name": "biology", "summary": "Python snake species"},
            {"hf_id": "b/code", "name": "code", "summary": "Python programming code generation"},
        ]
        ranks = _sparse_rank("Python code generation", candidates)

        # "code" candidate should rank higher (lower rank number)
        assert ranks["b/code"] < ranks["a/biology"]

    def test_rrf_fusion_combines_scores(self, patch_deps):
        patch_deps.vectorstore.similarity_search.return_value = []

        from workflow.nodes.retrieval import _hybrid_search

        candidates = [
            {"hf_id": "ds/a", "name": "alpha", "summary": "Alpha dataset"},
            {"hf_id": "ds/b", "name": "beta", "summary": "Beta dataset"},
        ]
        result = _hybrid_search(patch_deps, "alpha", candidates, target="dataset")

        # Should return candidates (order may vary)
        assert len(result) <= len(candidates)
        assert all(c["hf_id"] in ["ds/a", "ds/b"] for c in result)

    def test_fallback_to_vectorstore_when_no_candidates(self, patch_deps):
        """When pre-filter returns no candidates, hybrid search returns empty
        list instead of querying vectors directly — prevents phantom results."""
        patch_deps.vectorstore.similarity_search.return_value = []

        from workflow.nodes.retrieval import _hybrid_search

        result = _hybrid_search(patch_deps, "coding datasets", [], target="dataset")

        assert len(result) == 0
        # Vectorstore should NOT be consulted when there are no DB candidates
        patch_deps.vectorstore.similarity_search.assert_not_called()


# ===================================================================
# Step 4: Re-ranking (LLM cross-encoder)
# ===================================================================


class TestReranking:
    """Step 4: LLM cross-encoder re-ranks candidates by relevance."""

    def test_reranker_reorders_candidates(self, patch_deps):
        # LLM scores: candidate 2 is most relevant
        patch_deps.reranker_chain.invoke.return_value = json.dumps([3, 9, 1, 5, 7, 2])

        from workflow.nodes.retrieval import _rerank

        candidates = [
            {"hf_id": f"ds/{i}", "task_categories": "[\"causal_lm\"]", "languages": "[]", "summary": f"Dataset {i}"}
            for i in range(6)
        ]
        result = _rerank(patch_deps, "best coding dataset", candidates, target="dataset")

        assert len(result) == 5  # TOP_K = 5
        assert result[0]["hf_id"] == "ds/1"  # highest score (9)

    def test_reranker_fallback_on_invalid_json(self, patch_deps):
        patch_deps.reranker_chain.invoke.return_value = "not valid json"

        from workflow.nodes.retrieval import _rerank

        candidates = [
            {"hf_id": f"ds/{i}", "task_categories": "[\"causal_lm\"]", "summary": f"Dataset {i}"}            for i in range(6)
        ]
        result = _rerank(patch_deps, "query", candidates, target="dataset")

        # Should fall back to original order, take top 5
        assert len(result) == 5
        assert result[0]["hf_id"] == "ds/0"

    def test_reranker_skipped_for_small_pool(self, patch_deps):
        from workflow.nodes.retrieval import _rerank

        candidates = [
            {"hf_id": "ds/0", "task_categories": "[\"causal_lm\"]", "languages": "[]", "summary": "Only one"}
        ]
        result = _rerank(patch_deps, "query", candidates, target="dataset")

        # Should not invoke reranker
        patch_deps.reranker_chain.invoke.assert_not_called()
        assert len(result) == 1


# ===================================================================
# Full pipeline integration
# ===================================================================


class TestEndToEndRetrieval:
    """Full pipeline integration tests."""

    def test_empty_query_returns_empty(self, patch_deps):
        from workflow.nodes.retrieval import _retrieve

        result = _retrieve(make_query_state(query=""))

        assert result["results"] == []
        patch_deps.query_translator_chain.invoke.assert_not_called()

    @patch("workflow.nodes.retrieval._pre_filter")
    @patch("workflow.nodes.retrieval._map_models")
    def test_pipeline_calls_all_steps(self, mock_map, mock_prefilter, patch_deps):
        structured = _make_structured_query(
            semantic_query="coding datasets",
            task="text-generation",
        )
        patch_deps.query_translator_chain.invoke.return_value = structured
        patch_deps.vectorstore.similarity_search.return_value = []

        mock_prefilter.return_value = [
            {"hf_id": "bigcode/stack", "name": "stack", "summary": "Code data",
             "task_categories": "[\"text-generation\"]", "languages": "[]",
             "downloads": 100, "likes": 50, "db_id": 1},
        ]
        mock_map.return_value = [
            {"hf_id": "bigcode/stack", "task_categories": "[\"text-generation\"]", "languages": "[]",
             "summary": "Code data", "downloads": 100, "likes": 50,
             "models": []},
        ]

        from workflow.nodes.retrieval import _retrieve

        result = _retrieve(make_query_state(query="best coding datasets"))

        # Translation was called
        patch_deps.query_translator_chain.invoke.assert_called_once()
        # Pre-filter was called
        mock_prefilter.assert_called_once()
        # Results returned
        assert len(result["results"]) == 1
        assert result["results"][0]["hf_id"] == "bigcode/stack"
        assert result["stage"] == "retrieval_complete"


# ===================================================================
# Step 5: Model Mapping
# ===================================================================


class TestModelMapping:
    """Step 5: SQL JOIN maps models to top datasets."""

    def test_map_models_adds_empty_list_when_no_db_id(self, patch_deps):
        from workflow.nodes.retrieval import _map_models

        candidates = [
            {"hf_id": "ds/a", "db_id": None, "task_categories": "[]", "languages": "[]", "summary": "test"},
        ]
        result = _map_models(candidates)

        assert result[0]["models"] == []

    def test_map_models_preserves_dataset_fields(self, patch_deps):
        from workflow.nodes.retrieval import _map_models

        candidates = [
            {"hf_id": "ds/a", "db_id": None, "task_categories": "[\"question-answering\"]", "languages": "[\"en\"]",
             "summary": "Medical QA",
             "downloads": 500, "likes": 100},
        ]
        result = _map_models(candidates)

        assert result[0]["hf_id"] == "ds/a"
        assert result[0]["task_categories"] == '[\"question-answering\"]'


# ===================================================================
# Model Query Translation
# ===================================================================


class TestModelQueryTranslation:
    """Step 1 (model target): LLM extracts ModelStructuredQuery from natural language."""

    def test_translates_model_license_filter(self, patch_deps):
        structured = _make_model_structured_query(
            semantic_query="GPT2 models",
            architecture="gpt2",
            license="apache-2.0",
        )
        patch_deps.model_query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "Find Apache-2.0 licensed GPT2 models", target="model")

        assert result.license == "apache-2.0"
        assert result.architecture == "gpt2"

    def test_translates_model_language_filter(self, patch_deps):
        structured = _make_model_structured_query(
            semantic_query="translation models",
            task="translation",
            language="en",
        )
        patch_deps.model_query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "English translation models", target="model")

        assert result.language == "en"
        assert result.task == "translation"

    def test_translates_model_size_filter(self, patch_deps):
        structured = _make_model_structured_query(
            semantic_query="transformer models",
            max_parameters=1000000000,
        )
        patch_deps.model_query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "Small transformer models under 1B parameters", target="model")

        assert result.max_parameters == 1000000000
        assert result.min_parameters is None

    def test_translates_model_base_model_filter(self, patch_deps):
        structured = _make_model_structured_query(
            semantic_query="fine-tuned models",
            base_model="meta-llama/Llama-2-7b",
            min_parameters=7000000000,
        )
        patch_deps.model_query_translator_chain.invoke.return_value = structured

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "Large models fine-tuned from Llama-2", target="model")

        assert result.base_model == "meta-llama/Llama-2-7b"
        assert result.min_parameters == 7000000000

    def test_model_fallback_includes_new_fields(self, patch_deps):
        """When model query translation fails, fallback has all new fields as None."""
        patch_deps.model_query_translator_chain.invoke.side_effect = Exception("LLM error")

        from workflow.nodes.retrieval import _translate_query

        result = _translate_query(patch_deps, "some query", target="model")

        assert result.semantic_query == "some query"
        assert result.license is None
        assert result.language is None
        assert result.base_model is None
        assert result.min_disk_size_bytes is None
        assert result.max_disk_size_bytes is None
        assert result.min_disk_size_kb is None
        assert result.max_disk_size_kb is None
        assert result.min_disk_size_mb is None
        assert result.max_disk_size_mb is None
        assert result.min_disk_size_gb is None
        assert result.max_disk_size_gb is None
        assert result.min_disk_size_tb is None
        assert result.max_disk_size_tb is None
        assert result.min_parameters is None
        assert result.max_parameters is None
        # New search fields also None
        assert result.name is None
        assert result.model_type is None
        assert result.dataset_name is None
        # Original fields also None
        assert result.task is None
        assert result.architecture is None
        assert result.author is None
        assert result.library_name is None
        assert result.is_gated is None
        assert result.min_downloads is None
        assert result.min_likes is None


# ===================================================================
# Step 1b: Deterministic numerical filter validation
# ===================================================================


class TestValidateNumericalFilters:
    """Deterministic regex-based safety net for LLM-missed numerical filters."""

    def test_patches_min_disk_size_above(self):
        """'above 190GB' sets min_disk_size_bytes when LLM missed it."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "show models above 190GB", "model")

        assert result.min_disk_size_bytes == 190 * 1024 ** 3

    def test_patches_max_disk_size_below(self):
        """'smaller than 190GB' sets max_disk_size_bytes when LLM missed it."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "provide models smaller than 190gb", "model")

        assert result.max_disk_size_bytes == 190 * 1024 ** 3

    def test_patches_max_disk_size_under(self):
        """'under 5GB' sets max_disk_size_bytes."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "find models under 5GB", "model")

        assert result.max_disk_size_bytes == 5 * 1024 ** 3

    def test_patches_min_disk_size_greater_than(self):
        """'greater than 100GB' sets min_disk_size_bytes."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models greater than 100GB", "model")

        assert result.min_disk_size_bytes == 100 * 1024 ** 3

    def test_patches_min_disk_size_more_than(self):
        """'more than 50GB' sets min_disk_size_bytes."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_structured_query(semantic_query="datasets")
        result = _validate_numerical_filters(sq, "datasets more than 50GB", "dataset")

        assert result.min_disk_size_bytes == 50 * 1024 ** 3

    def test_patches_max_disk_size_less_than(self):
        """'less than 1GB' sets max_disk_size_bytes."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_structured_query(semantic_query="datasets")
        result = _validate_numerical_filters(sq, "datasets less than 1GB", "dataset")

        assert result.max_disk_size_bytes == 1 * 1024 ** 3

    def test_does_not_override_llm_value(self):
        """If LLM already set the field, regex should not overwrite it."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(
            semantic_query="models",
            min_disk_size_bytes=100 * 1024 ** 3,
        )
        result = _validate_numerical_filters(sq, "models above 190GB", "model")

        # Should keep the LLM's value
        assert result.min_disk_size_bytes == 100 * 1024 ** 3

    def test_no_patch_for_generic_query(self):
        """Generic queries without size mentions leave fields as None."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "show me all models", "model")

        assert result.min_disk_size_bytes is None
        assert result.max_disk_size_bytes is None
        assert result.min_downloads is None
        assert result.min_likes is None
        assert result.min_parameters is None
        assert result.max_parameters is None

    def test_patches_min_parameters(self):
        """'more than 7B parameters' sets min_parameters."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models more than 7B parameters", "model")

        assert result.min_parameters == 7_000_000_000

    def test_patches_max_parameters(self):
        """'under 1B parameters' sets max_parameters."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models under 1B parameters", "model")

        assert result.max_parameters == 1_000_000_000

    def test_patches_min_downloads(self):
        """'more than 5000 downloads' sets min_downloads."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models more than 5000 downloads", "model")

        assert result.min_downloads == 5000

    def test_patches_min_likes(self):
        """'above 100 likes' sets min_likes."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models above 100 likes", "model")

        assert result.min_likes == 100

    def test_mb_size_unit(self):
        """'less than 500MB' converts correctly."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models less than 500MB", "model")

        assert result.max_disk_size_bytes == 500 * 1024 ** 2

    def test_mb_size_does_not_set_parameters(self):
        """'below 500 mb' must NOT set max_parameters — only max_disk_size_bytes."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models below 500 mb", "model")

        assert result.max_disk_size_bytes == 500 * 1024 ** 2
        assert result.max_parameters is None

    def test_gb_size_does_not_set_parameters(self):
        """'under 2 gb' must NOT set max_parameters — 'b' in 'gb' is not 'billion'."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models under 2 gb", "model")

        assert result.max_disk_size_bytes == 2 * 1024 ** 3
        assert result.max_parameters is None

    def test_tb_size_unit(self):
        """'above 1TB' converts correctly."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models above 1TB", "model")

        assert result.min_disk_size_bytes == 1024 ** 4

    def test_at_least_keyword(self):
        """'at least 10GB' sets min_disk_size_bytes."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models at least 10GB", "model")

        assert result.min_disk_size_bytes == 10 * 1024 ** 3

    def test_at_most_keyword(self):
        """'at most 2GB' sets max_disk_size_bytes."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models at most 2GB", "model")

        assert result.max_disk_size_bytes == 2 * 1024 ** 3

    def test_no_more_than_keyword(self):
        """'no more than 50GB' sets max_disk_size_bytes."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models no more than 50GB", "model")

        assert result.max_disk_size_bytes == 50 * 1024 ** 3

    def test_params_not_patched_for_dataset_target(self):
        """Parameter filters should not be applied to dataset queries."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_structured_query(semantic_query="datasets")
        result = _validate_numerical_filters(sq, "datasets more than 7B parameters", "dataset")

        # StructuredQuery has no min_parameters field, should not crash
        assert not hasattr(result, "min_parameters")

    def test_downloads_with_k_suffix(self):
        """'more than 10k downloads' sets min_downloads=10000."""
        from workflow.nodes.retrieval import _validate_numerical_filters

        sq = _make_model_structured_query(semantic_query="models")
        result = _validate_numerical_filters(sq, "models more than 10k downloads", "model")

        assert result.min_downloads == 10_000


# ===================================================================
# Step 1c: Disk size normalization (per-unit → bytes)
# ===================================================================


class TestNormalizeDiskSizeToBytes:
    """Converts per-unit disk size fields (kb, mb, gb, tb) to bytes."""

    def test_normalizes_min_mb_to_bytes(self):
        """min_disk_size_mb=500 → min_disk_size_bytes=524288000."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_model_structured_query(min_disk_size_mb=500)
        result = _normalize_disk_size_to_bytes(sq)

        assert result.min_disk_size_bytes == 500 * 1024 ** 2
        assert result.min_disk_size_mb is None

    def test_normalizes_max_mb_to_bytes(self):
        """max_disk_size_mb=500 → max_disk_size_bytes=524288000."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_model_structured_query(max_disk_size_mb=500)
        result = _normalize_disk_size_to_bytes(sq)

        assert result.max_disk_size_bytes == 500 * 1024 ** 2
        assert result.max_disk_size_mb is None

    def test_normalizes_min_gb_to_bytes(self):
        """min_disk_size_gb=5 → min_disk_size_bytes=5*1024^3."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_structured_query(min_disk_size_gb=5)
        result = _normalize_disk_size_to_bytes(sq)

        assert result.min_disk_size_bytes == 5 * 1024 ** 3
        assert result.min_disk_size_gb is None

    def test_normalizes_max_gb_to_bytes(self):
        """max_disk_size_gb=10 → max_disk_size_bytes=10*1024^3."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_structured_query(max_disk_size_gb=10)
        result = _normalize_disk_size_to_bytes(sq)

        assert result.max_disk_size_bytes == 10 * 1024 ** 3
        assert result.max_disk_size_gb is None

    def test_normalizes_min_tb_to_bytes(self):
        """min_disk_size_tb=1 → min_disk_size_bytes=1024^4."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_model_structured_query(min_disk_size_tb=1)
        result = _normalize_disk_size_to_bytes(sq)

        assert result.min_disk_size_bytes == 1024 ** 4
        assert result.min_disk_size_tb is None

    def test_normalizes_max_kb_to_bytes(self):
        """max_disk_size_kb=256 → max_disk_size_bytes=262144."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_model_structured_query(max_disk_size_kb=256)
        result = _normalize_disk_size_to_bytes(sq)

        assert result.max_disk_size_bytes == 256 * 1024
        assert result.max_disk_size_kb is None

    def test_bytes_field_preserved_when_no_unit_fields(self):
        """If only min_disk_size_bytes is set, it is left unchanged."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_model_structured_query(min_disk_size_bytes=1073741824)
        result = _normalize_disk_size_to_bytes(sq)

        assert result.min_disk_size_bytes == 1073741824

    def test_no_size_fields_returns_unchanged(self):
        """When no size fields are set, nothing changes."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_structured_query(semantic_query="generic query")
        result = _normalize_disk_size_to_bytes(sq)

        assert result.min_disk_size_bytes is None
        assert result.max_disk_size_bytes is None

    def test_fractional_gb_normalized(self):
        """min_disk_size_gb=1.5 → min_disk_size_bytes=int(1.5*1024^3)."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_model_structured_query(min_disk_size_gb=1.5)
        result = _normalize_disk_size_to_bytes(sq)

        assert result.min_disk_size_bytes == int(1.5 * 1024 ** 3)
        assert result.min_disk_size_gb is None

    def test_unit_field_overrides_bytes_field(self):
        """Per-unit field takes precedence over a pre-existing bytes value."""
        from workflow.nodes.retrieval import _normalize_disk_size_to_bytes

        sq = _make_model_structured_query(
            max_disk_size_bytes=999,
            max_disk_size_mb=500,
        )
        result = _normalize_disk_size_to_bytes(sq)

        assert result.max_disk_size_bytes == 500 * 1024 ** 2
        assert result.max_disk_size_mb is None


# ===================================================================
# Helper: _count_active_filters
# ===================================================================


class TestCountActiveFilters:
    """Unit tests for the active filter counter."""

    def test_counts_active_filters_correctly(self):
        from workflow.nodes.retrieval import _count_active_filters

        sq = _make_model_structured_query(task="text-generation", license="mit")
        assert _count_active_filters(sq) == 2

    def test_zero_when_all_null(self):
        from workflow.nodes.retrieval import _count_active_filters

        sq = _make_model_structured_query()
        assert _count_active_filters(sq) == 0

    def test_excludes_per_unit_size_fields(self):
        """Per-unit fields (e.g. min_disk_size_gb) are skipped — they are
        consumed by normalization and should not count as active filters."""
        from workflow.nodes.retrieval import _count_active_filters

        sq = _make_model_structured_query(min_disk_size_gb=5)
        assert _count_active_filters(sq) == 0

    def test_counts_bytes_field(self):
        """min_disk_size_bytes is a real filter (not per-unit), should count."""
        from workflow.nodes.retrieval import _count_active_filters

        sq = _make_model_structured_query(min_disk_size_bytes=1024)
        assert _count_active_filters(sq) == 1

    def test_dataset_query_fields(self):
        from workflow.nodes.retrieval import _count_active_filters

        sq = _make_structured_query(task="text-classification", language="en", gated=False)
        assert _count_active_filters(sq) == 3


# ===================================================================
# Helper: _relax_query
# ===================================================================


class TestRelaxQuery:
    """Unit tests for query relaxation."""

    def test_relax_query_nulls_specified_fields(self):
        from workflow.nodes.retrieval import _relax_query

        sq = _make_model_structured_query(task="text-gen", license="mit", author="google")
        relaxed = _relax_query(sq, ["license", "author"])

        assert relaxed.task == "text-gen"
        assert relaxed.license is None
        assert relaxed.author is None

    def test_relax_query_does_not_mutate_original(self):
        from workflow.nodes.retrieval import _relax_query

        sq = _make_model_structured_query(license="mit")
        _relax_query(sq, ["license"])

        assert sq.license == "mit"

    def test_relax_query_ignores_nonexistent_fields(self):
        from workflow.nodes.retrieval import _relax_query

        sq = _make_structured_query(task="text-gen")
        relaxed = _relax_query(sq, ["nonexistent_field", "task"])

        assert relaxed.task is None

    def test_relax_query_preserves_semantic_query(self):
        from workflow.nodes.retrieval import _relax_query

        sq = _make_model_structured_query(
            semantic_query="coding models",
            task="text-generation",
        )
        relaxed = _relax_query(sq, ["task"])

        assert relaxed.semantic_query == "coding models"
        assert relaxed.task is None


# ===================================================================
# Progressive pre-filter relaxation
# ===================================================================


class TestPreFilterRelaxation:
    """Progressive filter relaxation when strict pre-filtering returns too few candidates."""

    @patch("workflow.nodes.retrieval._execute_pre_filter_query")
    def test_no_relaxation_when_enough_candidates(self, mock_exec, patch_deps):
        from workflow.nodes.retrieval import _pre_filter

        mock_exec.return_value = [{"hf_id": f"m/{i}"} for i in range(5)]
        sq = _make_model_structured_query(task="text-generation", license="mit")

        result = _pre_filter(sq, "model")

        assert len(result) == 5
        mock_exec.assert_called_once()

    @patch("workflow.nodes.retrieval._execute_pre_filter_query")
    def test_relaxes_tier1_when_too_few_candidates(self, mock_exec, patch_deps):
        """Tier 1 (boolean + numerical) dropped first when zero results."""
        from workflow.nodes.retrieval import _pre_filter

        mock_exec.side_effect = [
            [],  # Initial: 0 results
            [{"hf_id": f"m/{i}"} for i in range(5)],  # After tier 1 drop: 5 results
        ]
        sq = _make_model_structured_query(
            task="text-generation",
            is_gated=False,
            min_downloads=100,
        )

        result = _pre_filter(sq, "model")

        assert len(result) == 5
        assert mock_exec.call_count == 2
        # The second call's query should have is_gated=None and min_downloads=None
        relaxed_sq = mock_exec.call_args_list[1][0][0]
        assert relaxed_sq.is_gated is None
        assert relaxed_sq.min_downloads is None
        # But task should still be set
        assert relaxed_sq.task == "text-generation"

    @patch("workflow.nodes.retrieval._execute_pre_filter_query")
    def test_relaxes_multiple_tiers_until_threshold(self, mock_exec, patch_deps):
        """Needs two relaxation rounds to hit threshold."""
        from workflow.nodes.retrieval import _pre_filter

        mock_exec.side_effect = [
            [],  # Initial: 0
            [],  # After tier 1: still 0
            [{"hf_id": f"m/{i}"} for i in range(5)],  # After tier 2: 5
        ]
        sq = _make_model_structured_query(
            task="text-generation",
            license="mit",
            is_gated=False,
        )

        result = _pre_filter(sq, "model")

        assert len(result) == 5
        assert mock_exec.call_count == 3

    @patch("workflow.nodes.retrieval._execute_pre_filter_query")
    def test_no_relaxation_when_initial_query_has_results(self, mock_exec, patch_deps):
        """Even a single match is enough — relaxation only triggers on zero results."""
        from workflow.nodes.retrieval import _pre_filter

        single_result = [{"hf_id": "m/lonely"}]
        mock_exec.return_value = single_result

        sq = _make_model_structured_query(
            task="text-generation",
            license="mit",
            is_gated=False,
            author="google",
        )

        result = _pre_filter(sq, "model")

        assert len(result) == 1
        assert result[0]["hf_id"] == "m/lonely"
        # No relaxation: the initial query already returned results
        mock_exec.assert_called_once()

    @patch("workflow.nodes.retrieval._execute_pre_filter_query")
    def test_returns_whatever_available_after_all_tiers(self, mock_exec, patch_deps):
        """After exhausting all tiers with zero results, returns empty."""
        from workflow.nodes.retrieval import _pre_filter

        mock_exec.return_value = []

        sq = _make_model_structured_query(
            task="text-generation",
            license="mit",
            is_gated=False,
            author="google",
        )

        result = _pre_filter(sq, "model")

        assert len(result) == 0

    @patch("workflow.nodes.retrieval._execute_pre_filter_query")
    def test_no_relaxation_when_no_active_filters(self, mock_exec, patch_deps):
        """When only semantic_query is set, no relaxation loop runs."""
        from workflow.nodes.retrieval import _pre_filter

        mock_exec.return_value = []
        sq = _make_model_structured_query(semantic_query="anything")

        result = _pre_filter(sq, "model")

        assert result == []
        mock_exec.assert_called_once()

    @patch("workflow.nodes.retrieval._execute_pre_filter_query")
    def test_name_filter_never_relaxed(self, mock_exec, patch_deps):
        """Name filter is never dropped by progressive relaxation."""
        from workflow.nodes.retrieval import _pre_filter

        mock_exec.return_value = [{"hf_id": "m/0"}]
        sq = _make_model_structured_query(name="bert")

        result = _pre_filter(sq, "model")

        assert len(result) == 1
        # Only 1 call: name is not in any relaxation tier, and no other
        # filters are active, so relaxation loop has nothing to drop.
        assert mock_exec.call_count == 1
        # The structured query passed to the search still has name set.
        passed_sq = mock_exec.call_args_list[0][0][0]
        assert passed_sq.name == "bert"

    @patch("workflow.nodes.retrieval._execute_pre_filter_query")
    def test_dataset_relaxation_tiers(self, mock_exec, patch_deps):
        """Dataset-specific tiers work correctly."""
        from workflow.nodes.retrieval import _pre_filter

        mock_exec.side_effect = [
            [],  # Initial: 0
            [{"hf_id": f"d/{i}"} for i in range(5)],  # After tier 1 drop
        ]
        sq = _make_structured_query(
            task="text-classification",
            gated=False,
            license="mit",
        )

        result = _pre_filter(sq, "dataset")

        assert len(result) == 5
        assert mock_exec.call_count == 2
        relaxed_sq = mock_exec.call_args_list[1][0][0]
        assert relaxed_sq.gated is None  # Tier 1 for datasets includes gated
