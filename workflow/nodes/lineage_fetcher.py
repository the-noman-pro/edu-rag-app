"""Lineage fetcher node — maps datasets to downstream fine-tuned models with DB persistence.

Takes dataset identifiers and queries the HuggingFace API for all models
that declare each dataset in their training data. Persists model records
and dataset-model links to PostgreSQL.
"""

import json

from langchain_core.runnables import RunnableLambda
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from core.logger import get_logger

logger = get_logger(__name__)


def _fetch_lineage(state: dict) -> dict:
    """Query HF API for models trained on each dataset.

    For each dataset_id in the pipeline, fetches models that list it as
    training data. Upserts Model rows and creates DatasetModelLinks.
    Returns `model_links` dict keyed by dataset_id.
    """
    from workflow.dependencies import get_deps

    deps = get_deps()
    dataset_ids = state.get("dataset_ids", [])
    model_links = {}
    logs = []

    for dataset_id in dataset_ids:
        try:
            # 1. Fetch raw models (limit 10 to prevent excessive LLM wait time)
            models_meta = _fetch_models_for_dataset(deps.hf_client, dataset_id)

            # 2. Enrich with LLM extracted profiles
            enriched_models = _enrich_models(deps, models_meta)

            model_links[dataset_id] = enriched_models

            # 3. Persist models and links
            _persist_lineage(deps, dataset_id, enriched_models)

            logs.append(f"✓ Extracted {len(enriched_models)} downstream models for {dataset_id}")
            logger.info(f"Extracted {len(enriched_models)} models trained on {dataset_id}")
        except Exception as e:
            logs.append(f"✗ Failed to extract models for {dataset_id}: {str(e)}")
            logger.exception(f"Failed to fetch models for {dataset_id}")
            model_links[dataset_id] = []

    return {
        "model_links": model_links,
        "stage": "lineage_complete",
        "logs": logs,
    }


def _persist_lineage(deps, dataset_id: str, models: list[dict]) -> None:
    """Upsert Model rows and create DatasetModelLinks."""
    if not models:
        return

    try:
        from infrastructure.database.repository import upsert_model, link_dataset_model
        from infrastructure.database.connection import get_session
        from infrastructure.database.models import Dataset
        from langchain_core.documents import Document

        session = get_session()
        vectorstore_pending = []  # queue docs until DB commit succeeds
        try:
            # Find the dataset DB row
            dataset_row = session.query(Dataset).filter(
                Dataset.hf_id == dataset_id
            ).first()
            if not dataset_row:
                logger.warning(f"Dataset {dataset_id} not in DB, skipping lineage persist")
                return

            for model_data in models:
                model_hf_id = model_data.get("model_id", "")
                if not model_hf_id:
                    continue

                model_name = model_hf_id.split("/")[-1] if "/" in model_hf_id else model_hf_id

                model_row = upsert_model(
                    session,
                    hf_id=model_hf_id,
                    name=model_name,
                    author=model_data.get("author", ""),
                    pipeline_tag=model_data.get("pipeline_tag", ""),
                    downloads=model_data.get("downloads", 0),
                    likes=model_data.get("likes", 0),
                    library_name=model_data.get("library_name", ""),
                    tags=model_data.get("tags", ""),
                    created_at=model_data.get("created_at"),
                    gated=model_data.get("gated", False),
                    summary=model_data.get("summary"),
                    intended_uses=model_data.get("intended_uses", "[]"),
                    limitations=model_data.get("limitations", "[]"),
                    training_parameters=model_data.get("training_parameters"),
                    evaluation_results=model_data.get("evaluation_results"),
                    embedding=model_data.get("embedding"),
                    disk_size_bytes=model_data.get("disk_size_bytes"),
                    parameters=model_data.get("parameters"),
                    license=model_data.get("license"),
                    languages=model_data.get("languages", "[]"),
                    architecture=model_data.get("architecture", ""),
                    base_model=model_data.get("base_model"),
                    model_type=model_data.get("model_type", ""),
                    datasets=model_data.get("datasets", "[]"),
                )
                link_dataset_model(session, dataset_row.id, model_row.id)

                # Queue vectorstore write — only execute after DB commit succeeds
                summary = model_data.get("summary", "")
                if summary and model_data.get("embedding"):
                    vectorstore_pending.append((model_hf_id, summary))

            session.commit()
        except Exception:
            session.rollback()
            logger.exception(f"DB lineage persist failed for {dataset_id}")
            return  # skip vectorstore writes if DB failed
        finally:
            session.close()

        # Write to vectorstore only after DB commit succeeded
        for model_hf_id, description in vectorstore_pending:
            try:
                doc = Document(
                    page_content=description,
                    metadata={"hf_id": model_hf_id},
                )
                deps.model_vectorstore.add_documents([doc])
            except Exception:
                logger.warning(f"Vectorstore write failed for model {model_hf_id}")
    except Exception:
        logger.exception(f"DB persistence skipped for lineage of {dataset_id}")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _fetch_models_for_dataset(hf_client, dataset_id: str) -> list[dict]:
    """Fetch top models trained on a given dataset from HF Hub with deep info."""
    # 1. Get raw search results (limit 10 as requested)
    raw_models = list(
        hf_client.list_models(
            filter=f"dataset:{dataset_id}",
            limit=10,
            sort="downloads",
            direction=-1,
        )
    )

    enriched_list = []
    for rm in raw_models:
        model_id = getattr(rm, "id", "")
        if not model_id:
            continue

        try:
            info = hf_client.model_info(model_id, files_metadata=True)

            # Extract safetensor parameters if available
            parameters = None
            safetensors = getattr(info, "safetensors", None)
            if safetensors:
                if isinstance(safetensors, dict):
                    parameters = safetensors.get("total")
                else:
                    parameters = getattr(safetensors, "total", None)

            # Use usedStorage (authoritative) first, fall back to sibling sum
            disk_size_bytes = getattr(info, "usedStorage", None)
            if not disk_size_bytes:
                if hasattr(info, "siblings") and info.siblings:
                    disk_size_bytes = sum(f.size for f in info.siblings if hasattr(f, "size") and f.size)
                if not disk_size_bytes:
                    disk_size_bytes = None

            # Extract license from tags (e.g., "license:apache-2.0")
            tags_list = getattr(info, "tags", []) or []
            model_license = None
            for tag in tags_list:
                if tag.startswith("license:"):
                    model_license = tag.split(":", 1)[1]
                    break

            # Extract datasets from tags (e.g., "dataset:squad") + card_data.datasets
            dataset_tags = []
            for tag in tags_list:
                if tag.startswith("dataset:"):
                    ds_name = tag.split(":", 1)[1]
                    if ds_name not in dataset_tags:
                        dataset_tags.append(ds_name)
            card_data = getattr(info, "card_data", None) or {}
            if isinstance(card_data, dict):
                card_datasets = card_data.get("datasets", [])
                if isinstance(card_datasets, str):
                    card_datasets = [card_datasets]
                if isinstance(card_datasets, list):
                    for ds in card_datasets:
                        if isinstance(ds, str) and ds not in dataset_tags:
                            dataset_tags.append(ds)
            model_datasets = json.dumps(dataset_tags) if dataset_tags else "[]"

            # Extract languages from tags (ISO 639-1 two-letter codes)
            # Also check card_data for a 'language' key
            lang_tags = [tag for tag in tags_list if len(tag) == 2 and tag.isalpha()]
            if isinstance(card_data, dict):
                card_langs = card_data.get("language", [])
                if isinstance(card_langs, str):
                    card_langs = [card_langs]
                if isinstance(card_langs, list):
                    for lang in card_langs:
                        if isinstance(lang, str) and lang not in lang_tags:
                            lang_tags.append(lang)
            model_languages = json.dumps(lang_tags) if lang_tags else "[]"

            # Extract model_type and architecture from config
            config = getattr(info, "config", None) or {}
            if isinstance(config, dict):
                model_type = config.get("model_type", "")
                archs = config.get("architectures", [])
                architecture = archs[0] if archs else ""
            else:
                model_type = ""
                architecture = ""

            # pipeline_tag with fallback to transformers_info
            pipeline_tag = getattr(info, "pipeline_tag", "") or ""
            if not pipeline_tag:
                transformers_info = getattr(info, "transformers_info", None) or {}
                if isinstance(transformers_info, dict):
                    pipeline_tag = transformers_info.get("pipeline_tag", "") or ""

            # Extract base_model from tags or card_data
            base_model = None
            for tag in tags_list:
                if tag.startswith("base_model:"):
                    base_model = tag.split(":", 1)[1]
                    break
            if not base_model and isinstance(card_data, dict):
                card_base = card_data.get("base_model")
                if isinstance(card_base, list) and card_base:
                    base_model = card_base[0]
                elif isinstance(card_base, str):
                    base_model = card_base

            enriched_list.append({
                "model_id": model_id,
                "author": getattr(info, "author", ""),
                "pipeline_tag": pipeline_tag,
                "likes": getattr(info, "likes", 0),
                "downloads": getattr(info, "downloads", 0),
                "library_name": getattr(info, "library_name", ""),
                "tags": json.dumps(tags_list),
                "created_at": getattr(info, "created_at", None),
                "gated": bool(getattr(info, "gated", False)),
                "disk_size_bytes": disk_size_bytes,
                "parameters": parameters,
                "license": model_license,
                "languages": model_languages,
                "architecture": architecture,
                "base_model": base_model,
                "model_type": model_type,
                "datasets": model_datasets,
            })
        except Exception:
            logger.warning(f"Failed to fetch detailed info for model {model_id}")
            # Fallback to sparse data
            enriched_list.append({
                "model_id": model_id,
                "author": getattr(rm, "author", ""),
                "pipeline_tag": getattr(rm, "pipeline_tag", ""),
                "likes": getattr(rm, "likes", 0),
                "downloads": getattr(rm, "downloads", 0),
                "library_name": "",
                "tags": "[]",
                "created_at": None,
                "gated": False,
                "disk_size_bytes": None,
                "parameters": None,
                "license": None,
                "languages": "[]",
                "architecture": "",
                "base_model": None,
                "model_type": "",
                "datasets": "[]",
            })

    return enriched_list


def _enrich_models(deps, models_meta: list[dict]) -> list[dict]:
    """Fetch READMEs and extract via LLM for each model."""
    import warnings
    # Suppress HF Hub warnings about missing files
    warnings.filterwarnings("ignore", module="huggingface_hub")

    from core.config import settings
    token_limit = int(settings.context_token_limit * 0.8)

    for meta in models_meta:
        model_id = meta["model_id"]
        try:
            # Fetch Markdown README
            readme_path = deps.hf_client.hf_hub_download(
                repo_id=model_id,
                filename="README.md",
                repo_type="model",
            )
            with open(readme_path, "r", encoding="utf-8") as f:
                card_text = f.read()

            # Truncate to avoid blowing up context
            card_text = card_text[: token_limit * 3]

            if not card_text.strip():
                meta["summary"] = ""
                meta["intended_uses"] = "[]"
                meta["limitations"] = "[]"
                meta["training_parameters"] = None
                meta["evaluation_results"] = None
                continue

            # Extract profile via LLM
            profile = deps.model_extractor_chain.invoke({"card_text": card_text})

            # Use model_dump instead of dict for Pydantic v2
            profile_dict = profile.model_dump()

            # Flatten into individual fields
            meta["summary"] = profile_dict.get("description") or ""
            meta["intended_uses"] = json.dumps(profile_dict.get("intended_uses", []))
            meta["limitations"] = json.dumps(profile_dict.get("limitations", []))
            meta["training_parameters"] = profile_dict.get("training_parameters")
            meta["evaluation_results"] = profile_dict.get("evaluation_results")
            # Use README-extracted license as fallback if tag-sourced license is missing
            if not meta.get("license") and profile_dict.get("license"):
                meta["license"] = profile_dict["license"]

            # Create dense embedding from the model's description for semantic search
            summary = meta["summary"]
            if summary:
                try:
                    meta["embedding"] = deps.embeddings.embed_query(summary)
                except Exception:
                    logger.warning(f"Failed to generate embedding for model {model_id}")
                    meta["embedding"] = None
            else:
                meta["embedding"] = None

        except Exception as e:
            logger.warning(f"Could not extract profile for {model_id}: {e}")
            meta["summary"] = ""
            meta["intended_uses"] = "[]"
            meta["limitations"] = "[]"
            meta["training_parameters"] = None
            meta["evaluation_results"] = None

    return models_meta


lineage_fetcher_node = RunnableLambda(_fetch_lineage)
