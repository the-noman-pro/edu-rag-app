"""Repository layer — pure database upsert/link functions.

Keeps SQL out of workflow nodes. All functions take a SQLAlchemy session
as the first argument, making them easy to test with mocked sessions.
"""

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from infrastructure.database.models import Dataset, Model, DatasetModelLink
from core.logger import get_logger

logger = get_logger(__name__)


def upsert_dataset(
    session: Session,
    hf_id: str,
    name: str,
    downloads: int = 0,
    likes: int = 0,
    author: str = "",
    pretty_name: str = "",
    tags: str = "[]",
    task_categories: str = "[]",
    license: str | None = None,
    languages: str = "[]",
    size_category: str | None = None,
    data_format: str | None = None,
    modality: str | None = None,
    disk_size_bytes: int | None = None,
    created_at=None,
    gated: bool = False,
) -> Dataset:
    """Insert or update a Dataset row by hf_id."""
    stmt = pg_insert(Dataset).values(
        hf_id=hf_id,
        name=name,
        downloads=downloads,
        likes=likes,
        author=author,
        pretty_name=pretty_name,
        tags=tags,
        task_categories=task_categories,
        license=license,
        languages=languages,
        size_category=size_category,
        data_format=data_format,
        modality=modality,
        disk_size_bytes=disk_size_bytes,
        created_at=created_at,
        gated=gated,
    ).on_conflict_do_update(
        index_elements=["hf_id"],
        set_={
            "name": name,
            "downloads": downloads,
            "likes": likes,
            "author": author,
            "pretty_name": pretty_name,
            "tags": tags,
            "task_categories": task_categories,
            "license": license,
            "languages": languages,
            "size_category": size_category,
            "data_format": data_format,
            "modality": modality,
            "disk_size_bytes": disk_size_bytes,
            "created_at": created_at,
            "gated": gated,
        },
    ).returning(Dataset.id)

    result = session.execute(stmt)
    row_id = result.scalar_one()
    session.flush()
    logger.debug(f"Upserted dataset {hf_id} (id={row_id})")
    return session.get(Dataset, row_id)


def update_dataset_profile(
    session: Session,
    hf_id: str,
    summary: str,
    homepage_url: str | None = None,
    repository_url: str | None = None,
    paper_url: str | None = None,
    data_splits: str | None = None,
    data_fields: str | None = None,
    token_count: str | None = None,
    number_of_instances: str | None = None,
    source_data: str | None = None,
    processing_steps: str | None = None,
    has_human_annotations: bool | None = None,
    personal_and_sensitive_info: str | None = None,
    biases_and_limitations: str | None = None,
    citation: str | None = None,
    embedding: list[float] | None = None,
) -> None:
    """Update profile columns and optional embedding on an existing Dataset row."""
    dataset = session.query(Dataset).filter(Dataset.hf_id == hf_id).first()
    if not dataset:
        logger.warning(f"Dataset {hf_id} not found for profile update")
        return

    dataset.summary = summary
    dataset.homepage_url = homepage_url
    dataset.repository_url = repository_url
    dataset.paper_url = paper_url
    dataset.data_splits = data_splits
    dataset.data_fields = data_fields
    dataset.token_count = token_count
    dataset.number_of_instances = number_of_instances
    dataset.source_data = source_data
    dataset.processing_steps = processing_steps
    dataset.has_human_annotations = has_human_annotations
    dataset.personal_and_sensitive_info = personal_and_sensitive_info
    dataset.biases_and_limitations = biases_and_limitations
    dataset.citation = citation
    if embedding is not None:
        dataset.embedding = embedding
    session.flush()
    logger.debug(f"Updated profile for {hf_id}")


def upsert_model(
    session: Session,
    hf_id: str,
    name: str,
    author: str = "",
    pipeline_tag: str = "",
    downloads: int = 0,
    likes: int = 0,
    library_name: str = "",
    tags: str = "",
    created_at=None,
    gated: bool = False,
    summary: str | None = None,
    intended_uses: str | None = None,
    limitations: str | None = None,
    training_parameters: str | None = None,
    evaluation_results: str | None = None,
    embedding: list[float] | None = None,
    disk_size_bytes: int | None = None,
    parameters: int | None = None,
    license: str | None = None,
    languages: str = "[]",
    architecture: str = "",
    base_model: str | None = None,
    model_type: str | None = None,
    datasets: str = "[]",
) -> Model:
    """Insert or update a Model row by hf_id."""
    stmt = pg_insert(Model).values(
        hf_id=hf_id,
        name=name,
        author=author,
        pipeline_tag=pipeline_tag,
        downloads=downloads,
        likes=likes,
        library_name=library_name,
        tags=tags,
        created_at=created_at,
        gated=gated,
        summary=summary,
        intended_uses=intended_uses,
        limitations=limitations,
        training_parameters=training_parameters,
        evaluation_results=evaluation_results,
        embedding=embedding,
        disk_size_bytes=disk_size_bytes,
        parameters=parameters,
        license=license,
        languages=languages,
        architecture=architecture,
        base_model=base_model,
        model_type=model_type,
        datasets=datasets,
    ).on_conflict_do_update(
        index_elements=["hf_id"],
        set_={
            "name": name,
            "author": author,
            "pipeline_tag": pipeline_tag,
            "downloads": downloads,
            "likes": likes,
            "library_name": library_name,
            "tags": tags,
            "created_at": created_at,
            "gated": gated,
            "summary": summary,
            "intended_uses": intended_uses,
            "limitations": limitations,
            "training_parameters": training_parameters,
            "evaluation_results": evaluation_results,
            "embedding": embedding,
            "disk_size_bytes": disk_size_bytes,
            "parameters": parameters,
            "license": license,
            "languages": languages,
            "architecture": architecture,
            "base_model": base_model,
            "model_type": model_type,
            "datasets": datasets,
        },
    ).returning(Model.id)

    result = session.execute(stmt)
    row_id = result.scalar_one()
    session.flush()
    logger.debug(f"Upserted model {hf_id} (id={row_id})")
    return session.get(Model, row_id)


def link_dataset_model(
    session: Session,
    dataset_db_id: int,
    model_db_id: int,
) -> None:
    """Create a DatasetModelLink if it doesn't already exist."""
    stmt = pg_insert(DatasetModelLink).values(
        dataset_id=dataset_db_id,
        model_id=model_db_id,
    ).on_conflict_do_nothing(
        constraint="uq_dataset_model",
    )
    session.execute(stmt)
    session.flush()
    logger.debug(f"Linked dataset_id={dataset_db_id} → model_id={model_db_id}")


def search_datasets_filtered(
    session: Session,
    structured_query,
    limit: int = 50,
) -> list[Dataset]:
    """Query datasets with dynamic pre-filters derived from StructuredQuery.

    This is Step 2 (Pre-Filtering) of the retrieval pipeline.
    Narrows the search space before vector math is applied.

    Only non-null fields from the StructuredQuery generate WHERE clauses,
    so the LLM can safely emit null for anything the user didn't mention.
    """
    import json
    from sqlalchemy import func, or_, Text as TextType

    query = session.query(Dataset).filter(Dataset.summary.isnot(None))

    # --- Text / categorical filters ---

    task = getattr(structured_query, "task", None)
    if task:
        query = query.filter(
            or_(
                func.cast(Dataset.task_categories, TextType).ilike(f'%{task}%'),
                func.cast(Dataset.tags, TextType).ilike(f'%{task}%'),
            )
        )

    language = getattr(structured_query, "language", None)
    if language:
        query = query.filter(
            func.cast(Dataset.languages, TextType).ilike(f'%{language}%')
        )

    license_filter = getattr(structured_query, "license", None)
    if license_filter:
        query = query.filter(Dataset.license.ilike(f'%{license_filter}%'))

    author_filter = getattr(structured_query, "author", None)
    if author_filter:
        query = query.filter(Dataset.author.ilike(f'%{author_filter}%'))

    data_format_filter = getattr(structured_query, "data_format", None)
    if data_format_filter:
        query = query.filter(Dataset.data_format.ilike(f'%{data_format_filter}%'))

    modality_filter = getattr(structured_query, "modality", None)
    if modality_filter:
        query = query.filter(Dataset.modality.ilike(f'%{modality_filter}%'))

    size_category_filter = getattr(structured_query, "size_category", None)
    if size_category_filter:
        query = query.filter(Dataset.size_category.ilike(f'%{size_category_filter}%'))

    gated_filter = getattr(structured_query, "gated", None)
    if gated_filter is not None:
        query = query.filter(Dataset.gated == gated_filter)

    # --- Numerical range filters ---

    min_disk = getattr(structured_query, "min_disk_size_bytes", None)
    if min_disk is not None:
        query = query.filter(Dataset.disk_size_bytes >= min_disk)

    max_disk = getattr(structured_query, "max_disk_size_bytes", None)
    if max_disk is not None:
        query = query.filter(Dataset.disk_size_bytes <= max_disk)

    min_downloads = getattr(structured_query, "min_downloads", None)
    if min_downloads is not None:
        query = query.filter(Dataset.downloads >= min_downloads)

    min_likes = getattr(structured_query, "min_likes", None)
    if min_likes is not None:
        query = query.filter(Dataset.likes >= min_likes)

    rows = query.order_by(Dataset.downloads.desc().nullslast()).limit(limit).all()

    # Deduplicate in Python just in case (since .distinct() + order_by can be tricky in some PG setups)
    unique_rows = []
    seen = set()
    for r in rows:
        if r.hf_id not in seen:
            seen.add(r.hf_id)
            unique_rows.append(r)

    logger.debug(
        f"Pre-filter returned {len(unique_rows)} unique datasets (out of {len(rows)} raw) "
        f"(filters from StructuredQuery)"
    )
    return unique_rows


def get_models_for_datasets(
    session: Session,
    dataset_db_ids: list[int],
) -> dict[int, list[dict]]:
    """Fetch models linked to a list of dataset PKs via SQL JOIN.

    This is Step 5 (Relational Mapping) of the retrieval pipeline.
    Returns a dict keyed by dataset_db_id, each value is a list of model dicts.
    """
    if not dataset_db_ids:
        return {}

    links = (
        session.query(DatasetModelLink, Model)
        .join(Model, DatasetModelLink.model_id == Model.id)
        .filter(DatasetModelLink.dataset_id.in_(dataset_db_ids))
        .all()
    )

    result: dict[int, list[dict]] = {did: [] for did in dataset_db_ids}
    for link, model in links:
        result[link.dataset_id].append({
            "model_id": model.hf_id,
            "name": model.name,
            "author": model.author or "",
            "architecture": model.architecture or "",
        })

    logger.debug(
        f"Relational mapping: {sum(len(v) for v in result.values())} models "
        f"across {len(dataset_db_ids)} datasets"
    )
    return result


def search_models_filtered(
    session: Session,
    structured_query,
    limit: int = 50,
) -> list[Model]:
    """Query models with dynamic pre-filters derived from ModelStructuredQuery.

    This is Step 2 (Pre-Filtering) of the retrieval pipeline when target=model.
    Narrows the search space before vector math is applied.
    """
    from sqlalchemy import func, or_, Text as TextType

    query = session.query(Model)

    # --- Text / categorical filters ---

    task = getattr(structured_query, "task", None)
    if task:
        query = query.filter(
            or_(
                Model.pipeline_tag.ilike(f'%{task}%'),
                func.cast(Model.tags, TextType).ilike(f'%{task}%'),
            )
        )

    architecture = getattr(structured_query, "architecture", None)
    if architecture:
        query = query.filter(
            or_(
                Model.architecture.ilike(f'%{architecture}%'),
                func.cast(Model.tags, TextType).ilike(f'%{architecture}%'),
            )
        )

    author = getattr(structured_query, "author", None)
    if author:
        query = query.filter(Model.author.ilike(f'%{author}%'))

    library_name = getattr(structured_query, "library_name", None)
    if library_name:
        query = query.filter(Model.library_name.ilike(f'%{library_name}%'))

    license_filter = getattr(structured_query, "license", None)
    if license_filter:
        query = query.filter(Model.license.ilike(f'%{license_filter}%'))

    language_filter = getattr(structured_query, "language", None)
    if language_filter:
        query = query.filter(
            func.cast(Model.languages, TextType).ilike(f'%{language_filter}%')
        )

    base_model_filter = getattr(structured_query, "base_model", None)
    if base_model_filter:
        query = query.filter(Model.base_model.ilike(f'%{base_model_filter}%'))

    name_filter = getattr(structured_query, "name", None)
    if name_filter:
        query = query.filter(
            or_(
                Model.name.ilike(f'%{name_filter}%'),
                Model.hf_id.ilike(f'%{name_filter}%'),
            )
        )

    model_type_filter = getattr(structured_query, "model_type", None)
    if model_type_filter:
        query = query.filter(
            or_(
                Model.model_type.ilike(f'%{model_type_filter}%'),
                func.cast(Model.tags, TextType).ilike(f'%{model_type_filter}%'),
            )
        )

    dataset_name_filter = getattr(structured_query, "dataset_name", None)
    if dataset_name_filter:
        query = query.filter(
            func.cast(Model.datasets, TextType).ilike(f'%{dataset_name_filter}%')
        )

    gated_filter = getattr(structured_query, "is_gated", None)
    if gated_filter is not None:
        query = query.filter(Model.gated == gated_filter)

    # --- Numerical filters ---

    min_downloads = getattr(structured_query, "min_downloads", None)
    if min_downloads is not None:
        query = query.filter(Model.downloads >= min_downloads)

    min_likes = getattr(structured_query, "min_likes", None)
    if min_likes is not None:
        query = query.filter(Model.likes >= min_likes)

    min_disk = getattr(structured_query, "min_disk_size_bytes", None)
    if min_disk is not None:
        query = query.filter(Model.disk_size_bytes >= min_disk)

    max_disk = getattr(structured_query, "max_disk_size_bytes", None)
    if max_disk is not None:
        query = query.filter(Model.disk_size_bytes <= max_disk)

    min_params = getattr(structured_query, "min_parameters", None)
    if min_params is not None:
        query = query.filter(
            or_(Model.parameters.is_(None), Model.parameters >= min_params)
        )

    max_params = getattr(structured_query, "max_parameters", None)
    if max_params is not None:
        query = query.filter(
            or_(Model.parameters.is_(None), Model.parameters <= max_params)
        )

    rows = query.order_by(Model.downloads.desc().nullslast()).limit(limit).all()

    # Deduplicate in Python just in case
    unique_rows = []
    seen = set()
    for r in rows:
        if r.hf_id not in seen:
            seen.add(r.hf_id)
            unique_rows.append(r)

    logger.debug(
        f"Model pre-filter returned {len(unique_rows)} unique models (out of {len(rows)} raw) "
        f"(filters from ModelStructuredQuery)"
    )
    return unique_rows

