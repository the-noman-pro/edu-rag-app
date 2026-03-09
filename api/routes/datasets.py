"""Datasets route — list and filter datasets from the database."""

import json

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, Text as TextType
from sqlalchemy.orm import Session

from api.dependencies import get_db_session
from api.schemas import DatasetListResponse, DatasetResult
from infrastructure.database.models import Dataset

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


@router.get(
    "/datasets",
    response_model=DatasetListResponse,
    summary="List datasets",
    description="Paginated listing of profiled datasets, with optional domain and task filters.",
)
def list_datasets(
    task: str | None = Query(None, description="Filter by task category (e.g., 'text-classification')"),
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(20, ge=1, le=100, description="Max records to return"),
    session: Session = Depends(get_db_session),
) -> DatasetListResponse:
    """Query the datasets table with optional filters and pagination."""
    query = session.query(Dataset)

    if task:
        query = query.filter(
            func.cast(Dataset.task_categories, TextType).contains(task)
        )

    total = query.count()
    rows = query.order_by(Dataset.id.desc()).offset(skip).limit(limit).all()

    datasets = []
    for row in rows:
        try:
            tags = json.loads(row.tags) if row.tags else []
        except (json.JSONDecodeError, TypeError):
            tags = []

        datasets.append(
            DatasetResult(
                hf_id=row.hf_id,
                summary=row.summary or "",
                downloads=row.downloads or 0,
                likes=row.likes or 0,
                author=row.author or "",
                pretty_name=row.pretty_name or "",
                tags=tags,
                created_at=str(row.created_at) if row.created_at else None,
                gated=row.gated or False,
                task_categories=_parse_json_list(row.task_categories),
                languages=_parse_json_list(row.languages),
                license=row.license,
                homepage_url=row.homepage_url,
                repository_url=row.repository_url,
                paper_url=row.paper_url,
                data_splits=_parse_json_list(row.data_splits),
                data_fields=_parse_json_list(row.data_fields),
                token_count=row.token_count,
                number_of_instances=row.number_of_instances,
                source_data=_parse_json_list(row.source_data),
                processing_steps=_parse_json_list(row.processing_steps),
                has_human_annotations=row.has_human_annotations,
                personal_and_sensitive_info=row.personal_and_sensitive_info,
                biases_and_limitations=row.biases_and_limitations,
                citation=row.citation,
            )
        )

    return DatasetListResponse(
        datasets=datasets,
        count=len(datasets),
        total=total,
    )


@router.delete(
    "/datasets",
    summary="Clear all datasets",
    description="Deletes all datasets, models, and links from the database.",
)
def clear_datasets(session: Session = Depends(get_db_session)):
    """Truncate the datasets, models, and links tables."""
    from infrastructure.database.models import Dataset, Model, DatasetModelLink

    # Delete in order to respect foreign key constraints
    session.query(DatasetModelLink).delete()
    session.query(Model).delete()
    session.query(Dataset).delete()
    session.commit()

    return {"status": "success", "message": "All datasets and models cleared"}
