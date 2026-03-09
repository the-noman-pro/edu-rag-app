"""Data extractor node — LLM-driven dataset JSON extraction with DB persistence.

The core intelligence layer. Consumes cleaned dataset text and uses a
strict structured output LLM call to extract specific fields into a nested
JSON format, preventing hallucination.
Persists the flattened profile columns and vector embeddings to PostgreSQL.
"""

import json

from langchain_core.runnables import RunnableLambda
from langchain_core.documents import Document
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from core.logger import get_logger

logger = get_logger(__name__)


def _extract(state: dict) -> dict:
    """Extract factual metadata from each cleaned dataset card into JSON.

    Uses `data_extractor_chain` (structured output) from the dependency container.
    After classification, persists the profile columns to the database and embeds
    the summary into the vectorstore for retrieval.
    """
    from workflow.dependencies import get_deps

    deps = get_deps()
    cleaned_cards = state.get("cleaned_cards", {})
    profiles = {}
    logs = []

    for dataset_id, card_text in cleaned_cards.items():
        try:
            profile = _invoke_extractor(deps.data_extractor_chain, card_text)
            profile_dict = profile.model_dump()
            profiles[dataset_id] = profile_dict

            # Persist profile columns + embedding to DB
            _persist_extraction(deps, dataset_id, profile_dict)

            logs.append(f"✓ Extracted full JSON profile for {dataset_id}")
            logger.info(f"Extracted data for {dataset_id}")
        except Exception as e:
            logs.append(f"✗ Failed to extract data for {dataset_id}: {str(e)}")
            logger.exception(f"Failed to extract {dataset_id}")

    return {
        "profiles": profiles,
        "stage": "data_extraction_complete",
        "logs": logs,
    }


def _flatten_dataset_profile(profile_dict: dict) -> dict:
    """Unpack an ExtractedDatasetProfile dict into flat DB column kwargs."""
    urls = profile_dict.get("urls") or {}
    structure = profile_dict.get("dataset_structure") or {}
    stats = profile_dict.get("statistics") or {}
    creation = profile_dict.get("creation_and_curation") or {}
    considerations = profile_dict.get("considerations") or {}

    return {
        "homepage_url": urls.get("homepage_url"),
        "repository_url": urls.get("repository_url"),
        "paper_url": urls.get("paper_url"),
        "data_splits": json.dumps(structure.get("data_splits", [])),
        "data_fields": json.dumps(structure.get("data_fields", [])),
        "token_count": stats.get("token_count"),
        "number_of_instances": stats.get("number_of_instances"),
        "source_data": json.dumps(creation.get("source_data", [])),
        "processing_steps": json.dumps(creation.get("processing_steps", [])),
        "has_human_annotations": creation.get("has_human_annotations"),
        "personal_and_sensitive_info": considerations.get("personal_and_sensitive_info"),
        "biases_and_limitations": considerations.get("biases_and_limitations"),
        "citation": profile_dict.get("citation"),
    }


def _persist_extraction(deps, dataset_id: str, profile_dict: dict) -> None:
    """Update flattened profile columns in DB and add summary to vectorstore."""
    try:
        from infrastructure.database.repository import update_dataset_profile
        from infrastructure.database.connection import get_session

        # Safely pull the summary from the profile
        summary = profile_dict.get("description") or ""

        # Generate embedding for the summary
        embedding = None
        try:
            if summary:
                embedding = deps.embeddings.embed_query(summary)
        except Exception:
            logger.warning(f"Embedding generation failed for {dataset_id}")

        # Flatten nested profile dict into individual column values
        flat_fields = _flatten_dataset_profile(profile_dict)

        # Update profile columns in DB
        session = get_session()
        try:
            update_dataset_profile(
                session,
                hf_id=dataset_id,
                summary=summary,
                **flat_fields,
                embedding=embedding,
            )
            session.commit()
        except Exception:
            session.rollback()
            logger.exception(f"DB profile update failed for {dataset_id}")
        finally:
            session.close()

        # Add to vectorstore for retrieval
        if summary:
            try:
                doc = Document(
                    page_content=summary,
                    metadata={
                        "hf_id": dataset_id,
                    },
                )
                deps.vectorstore.add_documents([doc])
            except Exception:
                logger.warning(f"Vectorstore write failed for {dataset_id}")

    except Exception:
        logger.exception(f"DB persistence skipped for {dataset_id}")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _invoke_extractor(data_extractor_chain, card_text: str):
    """Invoke the extractor chain and return a validated ExtractedDatasetProfile."""
    return data_extractor_chain.invoke({"card_text": card_text})


data_extractor_node = RunnableLambda(_extract)
