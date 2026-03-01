"""Tests for StrEnum constants — domain/constants.py."""

from domain.constants import Agent, Route, CacheResult, NodeName


class TestAgent:
    def test_values(self):
        assert Agent.EDUCATION == "education"
        assert Agent.MATH == "math"

    def test_is_str(self):
        assert isinstance(Agent.EDUCATION, str)
        assert f"Agent: {Agent.EDUCATION}" == "Agent: education"

    def test_membership(self):
        assert "education" in [a.value for a in Agent]
        assert "math" in [a.value for a in Agent]


class TestRoute:
    def test_values(self):
        assert Route.SEARCH == "search"
        assert Route.MEMORY == "memory"


class TestCacheResult:
    def test_values(self):
        assert CacheResult.HIT == "cache_hit"
        assert CacheResult.MISS == "cache_miss"


class TestNodeName:
    def test_all_nodes_present(self):
        names = {n.value for n in NodeName}
        expected = {
            "supervisor",
            "router",
            "cache_search",
            "retrieve",
            "generate",
            "math",
        }
        assert names == expected
