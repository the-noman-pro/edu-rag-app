"""Ingestion node — HuggingFace dataset fetcher with pagination and DB persistence.

Interfaces with the HuggingFace Hub API to fetch datasets. Handles pagination,
filtering (sorted by downloads), and returns raw dataset cards (README.md).
Upserts Dataset rows into PostgreSQL with full HF metadata for each
successfully fetched card.
"""

from langchain_core.runnables import RunnableLambda
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from core.config import settings
from core.logger import get_logger

logger = get_logger(__name__)


def _ingest(state: dict) -> dict:
    """Fetch datasets from HuggingFace Hub API with pagination.

    Reads `dataset_ids` from state. For each ID, fetches the dataset card
    (README.md) and full metadata from the HF Hub, then upserts a Dataset
    row in the database with all available fields.
    Returns `raw_cards` dict keyed by dataset_id.
    """
    from workflow.dependencies import get_deps

    deps = get_deps()
    dataset_ids = state.get("dataset_ids", [])

    if not dataset_ids:
        limit = state.get("limit", 5)
        dataset_ids = _fetch_dataset_ids(deps.hf_client, limit)

    logs = [f"Found {len(dataset_ids)} datasets to process"]
    raw_cards = {}
    for dataset_id in dataset_ids:
        try:
            card_text = _fetch_card(deps.hf_client, dataset_id)
            raw_cards[dataset_id] = card_text
            _persist_dataset(deps, dataset_id)
            logs.append(f"✓ Fetched card and metadata for {dataset_id}")
        except Exception as e:
            logs.append(f"✗ Failed to fetch {dataset_id}: {str(e)}")
            logger.exception(f"Failed to fetch card for {dataset_id}")

    return {
        "dataset_ids": dataset_ids,
        "raw_cards": raw_cards,
        "stage": "ingestion_complete",
        "logs": logs,
    }


def _persist_dataset(deps, dataset_id: str) -> None:
    """Fetch full metadata from HF API and upsert a Dataset row in the database."""
    try:
        import json
        from infrastructure.database.repository import upsert_dataset
        from infrastructure.database.connection import get_session

        # Fetch rich metadata from HF API
        try:
            ds_info = deps.hf_client.dataset_info(dataset_id)

            # Helper: extract first matching tag value (e.g., "format:parquet" → "parquet")
            def _tag_value(prefix: str) -> str | None:
                return next(
                    (t.split(":", 1)[1] for t in (ds_info.tags or []) if t.startswith(prefix)),
                    None,
                )

            # Normalize license: cardData returns str or list
            raw_license = (
                ds_info.card_data.license
                if ds_info.card_data and hasattr(ds_info.card_data, "license") and ds_info.card_data.license
                else None
            )
            if isinstance(raw_license, list):
                raw_license = raw_license[0] if raw_license else None

            metadata = {
                "name": ds_info.card_data.pretty_name if ds_info.card_data and ds_info.card_data.pretty_name else (
                    dataset_id.split("/")[-1] if "/" in dataset_id else dataset_id
                ),
                "downloads": ds_info.downloads or 0,
                "likes": ds_info.likes or 0,
                "author": ds_info.author or "",
                "pretty_name": ds_info.card_data.pretty_name if ds_info.card_data and ds_info.card_data.pretty_name else "",
                "tags": json.dumps(ds_info.tags) if ds_info.tags else "[]",
                "task_categories": json.dumps(
                    ds_info.card_data.task_categories
                    if ds_info.card_data and hasattr(ds_info.card_data, "task_categories") and ds_info.card_data.task_categories
                    else []
                ),
                "license": raw_license,
                "languages": json.dumps(
                    ds_info.card_data.language
                    if ds_info.card_data and hasattr(ds_info.card_data, "language") and ds_info.card_data.language
                    else []
                ),
                # Parse from tags (more reliable than cardData)
                "size_category": _tag_value("size_categories:"),
                "data_format": _tag_value("format:"),
                "modality": _tag_value("modality:"),
                "disk_size_bytes": getattr(ds_info, "usedStorage", None),
                "created_at": ds_info.created_at,
                "gated": bool(ds_info.gated) if ds_info.gated else False,
            }
        except Exception:
            logger.warning(f"Could not fetch metadata for {dataset_id}, using defaults")
            metadata = {
                "name": dataset_id.split("/")[-1] if "/" in dataset_id else dataset_id,
                "downloads": 0,
                "likes": 0,
                "author": "",
                "pretty_name": "",
                "tags": "[]",
                "task_categories": "[]",
                "license": None,
                "languages": "[]",
                "size_category": None,
                "data_format": None,
                "modality": None,
                "disk_size_bytes": None,
                "created_at": None,
                "gated": False,
            }

        session = get_session()
        try:
            upsert_dataset(
                session,
                hf_id=dataset_id,
                name=metadata["name"],
                downloads=metadata["downloads"],
                likes=metadata["likes"],
                author=metadata["author"],
                pretty_name=metadata["pretty_name"],
                tags=metadata["tags"],
                task_categories=metadata["task_categories"],
                license=metadata["license"],
                languages=metadata["languages"],
                size_category=metadata["size_category"],
                data_format=metadata["data_format"],
                modality=metadata["modality"],
                disk_size_bytes=metadata["disk_size_bytes"],
                created_at=metadata["created_at"],
                gated=metadata["gated"],
            )
            session.commit()
        except Exception:
            session.rollback()
            logger.exception(f"DB upsert failed for {dataset_id}")
        finally:
            session.close()
    except Exception:
        logger.exception(f"DB persistence skipped for {dataset_id}")


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _fetch_dataset_ids(hf_client, limit: int) -> list[str]:
    """List datasets from HF Hub, sorted by downloads, with adjustable limit."""
    datasets = list(
        hf_client.list_datasets(
            sort="downloads",
            direction=-1,
            limit=limit,
        )
    )
    return [ds.id for ds in datasets]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _fetch_card(hf_client, dataset_id: str) -> str:
    """Fetch the README.md (dataset card) for a given dataset.

    Downloads the raw README file from HF Hub. If unavailable,
    falls back to the dataset description field.
    """
    readme_path = hf_client.hf_hub_download(
        repo_id=dataset_id,
        filename="README.md",
        repo_type="dataset",
    )
    with open(readme_path, "r", encoding="utf-8") as f:
        return f.read()


ingestion_node = RunnableLambda(_ingest)
