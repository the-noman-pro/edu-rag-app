"""String enums for all magic strings used across the graph.

Centralising these constants prevents typos and gives IDE support
for auto-complete and refactoring.
"""

from enum import StrEnum


class NodeName(StrEnum):
    """LangGraph node identifiers."""

    INGESTION = "ingestion"
    CONTEXT_REDUCER = "context_reducer"
    DATA_EXTRACTOR = "data_extractor"
    LINEAGE_FETCHER = "lineage_fetcher"
    RETRIEVAL = "retrieval"
