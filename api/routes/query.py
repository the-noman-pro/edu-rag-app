"""Query route — synchronous retrieval (Agent 5)."""

import json
import uuid

from fastapi import APIRouter

from api.schemas import QueryRequest, QueryResponse, DatasetResult, ModelResult
from core.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


def _parse_json_list(value: str | list | None) -> list[str]:
    """Parse a JSON-encoded list string, or return as-is if already a list."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, TypeError):
            return []
    return []


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Semantic dataset search",
    description="Ask a natural language question. Returns matching datasets ranked by relevance.",
)
def query_datasets(request: QueryRequest) -> QueryResponse:
    """Run Agent 5 (retrieval) synchronously and return results."""
    from workflow import get_app

    app = get_app()
    result = app.invoke(
        {"query": request.question, "target": request.target},
        config={"configurable": {"thread_id": f"query-{uuid.uuid4().hex}"}},
    )

    raw_results = result.get("results", [])

    if request.target == "model":
        parsed_results = [
            ModelResult(
                hf_id=r.get("hf_id", ""),
                summary=r.get("summary", ""),
                architecture=r.get("architecture", ""),
                base_model=r.get("base_model"),
                author=r.get("author", ""),
                pipeline_tag=r.get("pipeline_tag", ""),
                downloads=r.get("downloads", 0),
                likes=r.get("likes", 0),
                disk_size_bytes=r.get("disk_size_bytes"),
                parameters=r.get("parameters"),
                intended_uses=_parse_json_list(r.get("intended_uses", "[]")),
                limitations=_parse_json_list(r.get("limitations", "[]")),
                training_parameters=r.get("training_parameters"),
                evaluation_results=r.get("evaluation_results"),
                license=r.get("license"),
                languages=_parse_json_list(r.get("languages", "[]")),
                model_type=r.get("model_type", ""),
                datasets=_parse_json_list(r.get("datasets", "[]")),
            )
            for r in raw_results
            if r.get("hf_id")  # skip entries without hf_id
        ]
        # Final deduplication by hf_id
        seen_ids: set[str] = set()
        deduped_results: list[ModelResult] = []
        for mr in parsed_results:
            if mr.hf_id not in seen_ids:
                seen_ids.add(mr.hf_id)
                deduped_results.append(mr)
        parsed_results = deduped_results
    else:
        parsed_results = [
            DatasetResult(
                hf_id=r.get("hf_id", ""),
                summary=r.get("summary", ""),
                downloads=r.get("downloads", 0),
                likes=r.get("likes", 0),
                task_categories=_parse_json_list(r.get("task_categories", "[]")),
                languages=_parse_json_list(r.get("languages", "[]")),
                license=r.get("license", ""),
                homepage_url=r.get("homepage_url"),
                repository_url=r.get("repository_url"),
                paper_url=r.get("paper_url"),
                data_splits=_parse_json_list(r.get("data_splits", "[]")),
                data_fields=_parse_json_list(r.get("data_fields", "[]")),
                token_count=r.get("token_count"),
                number_of_instances=r.get("number_of_instances"),
                source_data=_parse_json_list(r.get("source_data", "[]")),
                processing_steps=_parse_json_list(r.get("processing_steps", "[]")),
                has_human_annotations=r.get("has_human_annotations"),
                personal_and_sensitive_info=r.get("personal_and_sensitive_info"),
                biases_and_limitations=r.get("biases_and_limitations"),
                citation=r.get("citation"),
            )
            for r in raw_results
            if r.get("hf_id")  # skip entries without hf_id
        ]
        # Final deduplication by hf_id
        seen_ids = set()
        deduped_results = []
        for dr in parsed_results:
            if dr.hf_id not in seen_ids:
                seen_ids.add(dr.hf_id)
                deduped_results.append(dr)
        parsed_results = deduped_results

    logger.info(f"Query '{request.question[:50]}' returned {len(parsed_results)} results")

    return QueryResponse(
        query=request.question,
        target=request.target,
        results=parsed_results,
        count=len(parsed_results),
    )
