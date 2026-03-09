"""Tests for edge routing functions — workflow/edges.py."""

from workflow.edges import route_pipeline_or_query
from domain.constants import NodeName


class TestRoutePipelineOrQuery:
    def test_routes_to_retrieval_when_query_present(self):
        state = {"query": "best medical dataset?"}
        assert route_pipeline_or_query(state) == NodeName.RETRIEVAL

    def test_routes_to_ingestion_when_no_query(self):
        state = {"dataset_ids": ["some/dataset"]}
        assert route_pipeline_or_query(state) == NodeName.INGESTION

    def test_routes_to_ingestion_when_query_empty(self):
        state = {"query": ""}
        assert route_pipeline_or_query(state) == NodeName.INGESTION

    def test_routes_to_ingestion_when_query_missing(self):
        state = {}
        assert route_pipeline_or_query(state) == NodeName.INGESTION
