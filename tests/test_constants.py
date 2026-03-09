"""Tests for StrEnum constants — domain/constants.py."""

from domain.constants import NodeName


class TestNodeName:
    def test_all_nodes_present(self):
        names = {n.value for n in NodeName}
        expected = {
            "ingestion",
            "context_reducer",
            "data_extractor",
            "lineage_fetcher",
            "retrieval",
        }
        assert names == expected
