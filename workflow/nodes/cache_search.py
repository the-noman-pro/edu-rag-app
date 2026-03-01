"""Cache search node — checks Chroma for semantically similar cached questions."""

from langchain_core.runnables import RunnableLambda

from workflow.dependencies import deps
from core.config import settings
from core.logger import get_logger

logger = get_logger(__name__)


def _cache_search(state: dict) -> dict:
    """Search Chroma for a cached answer. Returns cache_hit=True if found."""
    logger.debug("Searching Chroma cache...")

    results = deps.vectorstore.similarity_search_with_score(
        query=state["question"], k=3
    )

    logger.debug(f"Total results found: {len(results)}")
    for doc, score in results:
        logger.debug(f"Score: {score} | Content: {doc.page_content[:100]}")

    if results:
        best_doc, best_score = results[0]
        logger.debug(
            f"Best score: {best_score} | Threshold: {settings.cache_distance_threshold}"
        )

        if best_score < settings.cache_distance_threshold:
            logger.debug(
                f"Cache hit — skipping Wikipedia (matched: {best_doc.page_content})"
            )

            # Retrieve the Wikipedia context saved as metadata
            context = best_doc.metadata.get("context", "")
            return {"context": context, "cache_hit": True}

    logger.debug("Cache miss — will call Wikipedia")
    return {"context": "", "cache_hit": False}


cache_search_node = RunnableLambda(_cache_search)
