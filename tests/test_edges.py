"""Tests for edge routing functions — workflow/edges.py."""

from workflow.edges import route_by_agent, route_by_query, route_by_cache
from domain.constants import Agent, Route, CacheResult


class TestRouteByAgent:
    def test_routes_to_education(self):
        assert route_by_agent({"agent": "education"}) == Agent.EDUCATION

    def test_routes_to_math(self):
        assert route_by_agent({"agent": "math"}) == Agent.MATH

    def test_returns_raw_value_for_unknown(self):
        result = route_by_agent({"agent": "unknown"})
        assert result == "unknown"


class TestRouteByQuery:
    def test_routes_to_search(self):
        assert route_by_query({"route": "search"}) == Route.SEARCH

    def test_routes_to_memory(self):
        assert route_by_query({"route": "memory"}) == Route.MEMORY


class TestRouteByCache:
    def test_cache_hit(self):
        assert route_by_cache({"cache_hit": True}) == CacheResult.HIT

    def test_cache_miss_false(self):
        assert route_by_cache({"cache_hit": False}) == CacheResult.MISS

    def test_cache_miss_missing_key(self):
        assert route_by_cache({}) == CacheResult.MISS

    def test_cache_miss_none(self):
        assert route_by_cache({"cache_hit": None}) == CacheResult.MISS
