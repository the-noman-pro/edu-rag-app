"""Edge routing functions — used by LangGraph conditional edges."""

from typing import Literal

from domain.constants import Agent, Route, CacheResult


def route_by_agent(state: dict) -> Literal[Agent.KNOWLEDGE, Agent.CALCULATOR]:
    """Route based on supervisor's agent classification ('knowledge' or 'calculator')."""
    return state["agent"]


def route_by_query(state: dict) -> Literal[Route.SEARCH, Route.MEMORY]:
    """Route based on router's query classification ('search' or 'memory')."""
    return state["route"]


def route_by_cache(state: dict) -> Literal[CacheResult.HIT, CacheResult.MISS]:
    """Route based on cache lookup result ('cache_hit' or 'cache_miss')."""
    return CacheResult.HIT if state.get("cache_hit") else CacheResult.MISS
