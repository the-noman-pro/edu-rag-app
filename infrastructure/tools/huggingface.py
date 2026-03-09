"""HuggingFace Hub API client — dataset listing, card fetching, model search."""

import time

import requests
from huggingface_hub import HfApi

from core.config import settings
from core.logger import get_logger

logger = get_logger(__name__)

hf_client = HfApi(token=settings.huggingface_token)


# ---------------------------------------------------------------------------
# Dynamic HF task categories (cached with 24h TTL)
# ---------------------------------------------------------------------------

_HF_TASKS_URL = "https://huggingface.co/api/tasks"
_cached_tasks: list[str] | None = None
_cached_tasks_time: float = 0.0
_CACHE_TTL_SECONDS = 86_400  # 24 hours


def fetch_hf_task_categories() -> list[str]:
    """Fetch all valid task category IDs from the HuggingFace API.

    Results are cached for 24 hours to avoid repeated network calls.
    Falls back to a static list if the API call fails.
    """
    global _cached_tasks, _cached_tasks_time

    now = time.time()
    if _cached_tasks is not None and (now - _cached_tasks_time) < _CACHE_TTL_SECONDS:
        return _cached_tasks

    try:
        resp = requests.get(_HF_TASKS_URL, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        tasks = sorted(data.keys())
        _cached_tasks = tasks
        _cached_tasks_time = now
        logger.info(f"Fetched {len(tasks)} task categories from HuggingFace API")
        return tasks
    except Exception:
        logger.warning("Failed to fetch HF task categories, using fallback list")
        return _get_fallback_tasks()


def _get_fallback_tasks() -> list[str]:
    """Static fallback task list in case the HF API is unreachable."""
    return [
        "any-to-any",
        "audio-classification",
        "audio-text-to-text",
        "audio-to-audio",
        "automatic-speech-recognition",
        "depth-estimation",
        "document-question-answering",
        "feature-extraction",
        "fill-mask",
        "image-classification",
        "image-feature-extraction",
        "image-segmentation",
        "image-text-to-image",
        "image-text-to-text",
        "image-text-to-video",
        "image-to-3d",
        "image-to-image",
        "image-to-text",
        "image-to-video",
        "keypoint-detection",
        "mask-generation",
        "object-detection",
        "question-answering",
        "reinforcement-learning",
        "sentence-similarity",
        "summarization",
        "table-question-answering",
        "tabular-classification",
        "tabular-regression",
        "text-classification",
        "text-generation",
        "text-ranking",
        "text-to-3d",
        "text-to-image",
        "text-to-speech",
        "text-to-video",
        "token-classification",
        "translation",
        "unconditional-image-generation",
        "video-classification",
        "video-text-to-text",
        "video-to-video",
        "visual-document-retrieval",
        "visual-question-answering",
        "zero-shot-classification",
        "zero-shot-image-classification",
        "zero-shot-object-detection",
    ]
