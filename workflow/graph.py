"""Graph construction — builds and compiles the LangGraph state machine."""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from domain.state import PipelineState
from workflow.edges import route_pipeline_or_query
from domain.constants import NodeName
from workflow.nodes.ingestion import ingestion_node
from workflow.nodes.context_reducer import context_reducer_node
from workflow.nodes.data_extractor import data_extractor_node
from workflow.nodes.lineage_fetcher import lineage_fetcher_node
from workflow.nodes.retrieval import retrieval_node


def build_graph():
    """Build and compile the DataLoom pipeline graph."""
    graph_builder = StateGraph(PipelineState)

    # Register nodes
    graph_builder.add_node(NodeName.INGESTION, ingestion_node)
    graph_builder.add_node(NodeName.CONTEXT_REDUCER, context_reducer_node)
    graph_builder.add_node(NodeName.DATA_EXTRACTOR, data_extractor_node)
    graph_builder.add_node(NodeName.LINEAGE_FETCHER, lineage_fetcher_node)
    graph_builder.add_node(NodeName.RETRIEVAL, retrieval_node)

    # Entry point — route to pipeline or query
    graph_builder.add_conditional_edges(
        START,
        route_pipeline_or_query,
        {
            NodeName.INGESTION: NodeName.INGESTION,
            NodeName.RETRIEVAL: NodeName.RETRIEVAL,
        },
    )

    # Pipeline flow: ingestion → context_reducer → data_extractor → lineage_fetcher → END
    graph_builder.add_edge(NodeName.INGESTION, NodeName.CONTEXT_REDUCER)
    graph_builder.add_edge(NodeName.CONTEXT_REDUCER, NodeName.DATA_EXTRACTOR)
    graph_builder.add_edge(NodeName.DATA_EXTRACTOR, NodeName.LINEAGE_FETCHER)
    graph_builder.add_edge(NodeName.LINEAGE_FETCHER, END)

    # Query flow: retrieval → END
    graph_builder.add_edge(NodeName.RETRIEVAL, END)

    memory = MemorySaver()
    return graph_builder.compile(checkpointer=memory)
