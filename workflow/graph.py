"""Graph construction — builds and compiles the LangGraph state machine."""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from domain.state import State
from workflow.edges import route_by_agent, route_by_query, route_by_cache
from domain.constants import Agent, Route, CacheResult, NodeName
from workflow.nodes.supervisor import supervisor_node
from workflow.nodes.router import router_node
from workflow.nodes.cache_search import cache_search_node
from workflow.nodes.wiki_retriever import wiki_retrieve_node
from workflow.nodes.answer_generator import answer_generator_node
from workflow.nodes.math_solver import math_node


def build_graph():
    """Build and compile the educational RAG graph."""
    graph_builder = StateGraph(State)

    # Register nodes
    graph_builder.add_node(NodeName.SUPERVISOR, supervisor_node)
    graph_builder.add_node(NodeName.ROUTER, router_node)
    graph_builder.add_node(NodeName.CACHE_SEARCH, cache_search_node)
    graph_builder.add_node(NodeName.WIKI_RETRIEVE, wiki_retrieve_node)
    graph_builder.add_node(NodeName.GENERATE_ANSWER, answer_generator_node)
    graph_builder.add_node(NodeName.CALCULATOR, math_node)

    # Entry point
    graph_builder.add_edge(START, NodeName.SUPERVISOR)

    # Supervisor → agent routing
    graph_builder.add_conditional_edges(
        NodeName.SUPERVISOR,
        route_by_agent,
        {Agent.KNOWLEDGE: NodeName.ROUTER, Agent.CALCULATOR: NodeName.CALCULATOR},
    )

    # Knowledge agent → search or memory
    graph_builder.add_conditional_edges(
        NodeName.ROUTER,
        route_by_query,
        {Route.SEARCH: NodeName.CACHE_SEARCH, Route.MEMORY: NodeName.GENERATE_ANSWER},
    )

    # Cache search → hit or miss
    graph_builder.add_conditional_edges(
        NodeName.CACHE_SEARCH,
        route_by_cache,
        {
            CacheResult.HIT: NodeName.GENERATE_ANSWER,
            CacheResult.MISS: NodeName.WIKI_RETRIEVE,
        },
    )

    graph_builder.add_edge(NodeName.WIKI_RETRIEVE, NodeName.GENERATE_ANSWER)
    graph_builder.add_edge(NodeName.GENERATE_ANSWER, END)
    graph_builder.add_edge(NodeName.CALCULATOR, END)

    memory = MemorySaver()
    return graph_builder.compile(checkpointer=memory)
