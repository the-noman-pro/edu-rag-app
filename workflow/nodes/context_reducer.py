"""Context reducer node — sanitises dataset cards without losing context.

Strips heavy noise like base64 images, large data tables, huge log dumps,
and unneeded HTML/XML noise, while preserving all the dataset's text.
Truncation has been removed to retain full LLM context.
"""

import re

from langchain_core.runnables import RunnableLambda

from core.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns for content stripping
# ---------------------------------------------------------------------------

# Instead of blindly stripping all <...>, specifically target noisy HTML tags
# that don't add semantic value (like style, script, SVG, metrics badges).
_NOISY_HTML_RE = re.compile(
    r"<(details|summary|style|script|svg|path)[^>]*>.*?</\1>", 
    re.DOTALL | re.IGNORECASE
)
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")

_BASE64_RE = re.compile(r"data:[^;]+;base64,[A-Za-z0-9+/=]+", re.DOTALL)

# Extremely large tables (10+ rows) are likely just raw data dumps, not description.
_LARGE_TABLE_RE = re.compile(
    r"\|(?:[^\n]*\|){3,}\n(?:\|[-: ]+\|[-: ]+)+\n(?:\|[^\n]*\|\n){10,}",
    re.MULTILINE,
)

# Only remove massive log blocks (20+ lines) instead of small 5-line ones
_LOG_BLOCK_RE = re.compile(
    r"(?:^(?:INFO|DEBUG|WARNING|ERROR|WARN|TRACE)\b.*$\n?){20,}", 
    re.MULTILINE
)

_CONSECUTIVE_NEWLINES_RE = re.compile(r"\n{3,}")


def _reduce_context(state: dict) -> dict:
    """Sanitise raw dataset cards to remove token-heavy noise.
    
    Processes each card in `raw_cards` and strips noisy content like base64,
    enormous tables, and log dumps. Returns `cleaned_cards`.
    """
    raw_cards = state.get("raw_cards", {})
    cleaned_cards = {}
    logs = []

    for dataset_id, card_text in raw_cards.items():
        if not card_text:
            cleaned_cards[dataset_id] = ""
            continue
            
        cleaned = _sanitise(card_text)
        cleaned_cards[dataset_id] = cleaned
        
        logs.append(f"✓ Sanitized {dataset_id} ({len(card_text)} → {len(cleaned)} chars)")
        logger.info(f"Sanitized {dataset_id}: {len(card_text)} → {len(cleaned)} chars")

    return {
        "cleaned_cards": cleaned_cards,
        "stage": "context_reduction_complete",
        "logs": logs,
    }


def _sanitise(text: str) -> str:
    """Strip noisy HTML tags, base64 images, massive tables, and massive log blocks."""
    # 1. Remove specific noisy HTML blocks
    text = _NOISY_HTML_RE.sub("", text)
    text = _HTML_COMMENT_RE.sub("", text)
    
    # 2. Remove token-vampire formatting
    text = _BASE64_RE.sub("[image removed]", text)
    text = _LARGE_TABLE_RE.sub("[large data sample removed]", text)
    text = _LOG_BLOCK_RE.sub("[massive log dump removed]", text)
    
    # 3. Clean up hanging whitespace
    text = _CONSECUTIVE_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


context_reducer_node = RunnableLambda(_reduce_context)
