"""Tests for infrastructure/tools/huggingface.py — dynamic task category fetching."""

from unittest.mock import patch, MagicMock

import pytest


class TestFetchHfTaskCategories:
    """Verify the dynamic HF task category fetcher."""

    def test_returns_task_ids_from_api(self):
        """When the API responds successfully, return sorted task IDs."""
        from infrastructure.tools import huggingface

        # Reset cache
        huggingface._cached_tasks = None
        huggingface._cached_tasks_time = 0.0

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "text-classification": {"summary": "..."},
            "image-segmentation": {"summary": "..."},
            "audio-classification": {"summary": "..."},
        }
        mock_response.raise_for_status = MagicMock()

        with patch("infrastructure.tools.huggingface.requests.get", return_value=mock_response):
            result = huggingface.fetch_hf_task_categories()

        assert result == ["audio-classification", "image-segmentation", "text-classification"]

    def test_caches_results(self):
        """Second call should use cached results, not hit API again."""
        from infrastructure.tools import huggingface

        # Reset cache
        huggingface._cached_tasks = None
        huggingface._cached_tasks_time = 0.0

        mock_response = MagicMock()
        mock_response.json.return_value = {"text-classification": {}}
        mock_response.raise_for_status = MagicMock()

        with patch("infrastructure.tools.huggingface.requests.get", return_value=mock_response) as mock_get:
            huggingface.fetch_hf_task_categories()
            huggingface.fetch_hf_task_categories()

            assert mock_get.call_count == 1

        # Clean up cache
        huggingface._cached_tasks = None
        huggingface._cached_tasks_time = 0.0

    def test_fallback_on_api_failure(self):
        """When API fails, return the static fallback list."""
        from infrastructure.tools import huggingface

        # Reset cache
        huggingface._cached_tasks = None
        huggingface._cached_tasks_time = 0.0

        with patch("infrastructure.tools.huggingface.requests.get", side_effect=Exception("Network error")):
            result = huggingface.fetch_hf_task_categories()

        assert isinstance(result, list)
        assert len(result) > 30  # Fallback has 42+ items
        assert "text-classification" in result
        assert "image-segmentation" in result

        # Clean up
        huggingface._cached_tasks = None
        huggingface._cached_tasks_time = 0.0
