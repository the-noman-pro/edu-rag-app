"""Shared state passed between all graph nodes.

Uses custom reducers so that fields like `profiles` and `results` are not
silently overwritten when a node omits them from its return dict.
The `keep_latest` reducer preserves the most recent non-None value.
"""

from typing import TypedDict, Annotated


def keep_latest(current, new):
    """Reducer: keep the latest non-empty value, preserving current if new is empty."""
    return new if new else current


def _add_logs(current: list[str] | None, new: list[str] | None) -> list[str]:
    """Reducer: append new logs to the existing list."""
    if current is None:
        current = []
    if new is None:
        new = []
    return current + new


class PipelineState(TypedDict, total=False):
    """Shared state passed between all graph nodes.

    Dict/list fields use `keep_latest` reducer to prevent accidental
    overwrites when a node doesn't return a particular key.
    """

    dataset_ids: list[str]
    limit: int
    raw_cards: Annotated[dict, keep_latest]
    cleaned_cards: Annotated[dict, keep_latest]
    profiles: Annotated[dict, keep_latest]
    model_links: Annotated[dict, keep_latest]
    query: Annotated[str, keep_latest]
    target: Annotated[str, keep_latest]
    results: Annotated[list, keep_latest]
    stage: Annotated[str, keep_latest]
    logs: Annotated[list[str], _add_logs]
