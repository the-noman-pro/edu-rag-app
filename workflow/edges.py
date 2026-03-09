"""Edge routing functions — used by LangGraph conditional edges.

Pure functions that inspect state and return the next node.
No side effects — no DB queries, no API calls, no logging.
"""

from domain.constants import NodeName


def route_pipeline_or_query(state: dict) -> str:
    """Route to pipeline flow (ingestion) or query flow (retrieval) based on state.

    If the state contains a 'query' key, the user wants to search existing data.
    Otherwise, the pipeline ingestion flow is triggered.
    """
    if state.get("query"):
        return NodeName.RETRIEVAL
    return NodeName.INGESTION
