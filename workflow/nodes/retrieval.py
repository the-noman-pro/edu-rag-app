"""Advanced retrieval node — 5-step production-grade pipeline.

Pipeline: Translate → Validate → Pre-Filter → Hybrid Search (Dense + BM25) → Re-rank → Map Models

This replaces naive vector-only search with a structured, accurate pipeline
that eliminates domain mismatches and ensures precise model mapping.
"""

import json
import re

from langchain_core.runnables import RunnableLambda
from rank_bm25 import BM25Okapi

from core.logger import get_logger

logger = get_logger(__name__)

# Number of candidates to pull before re-ranking
_CANDIDATE_POOL_SIZE = 20
# Final results after re-ranking
_TOP_K = 5
# RRF constant (standard value from the literature)
_RRF_K = 60

# Minimum pre-filter candidates before progressive relaxation kicks in.
# Set to 1 so relaxation only triggers when zero results are found —
# if any filter matched, unmatched rows should not be mixed in.
_MIN_CANDIDATES = 1

# Filter fields to drop in progressive tiers (least important first).
# Within each tier, all listed fields are dropped simultaneously.
_MODEL_FILTER_DROP_TIERS = [
    ["is_gated", "min_likes", "min_downloads",
     "min_disk_size_bytes", "max_disk_size_bytes",
     "min_parameters", "max_parameters"],
    ["license", "library_name", "language"],
    ["model_type", "architecture", "task"],
    ["author", "dataset_name", "base_model"],
]

_DATASET_FILTER_DROP_TIERS = [
    ["gated", "min_likes", "min_downloads",
     "min_disk_size_bytes", "max_disk_size_bytes"],
    ["license", "data_format", "size_category"],
    ["modality", "language"],
    ["author", "task"],
]


def _retrieve(state: dict) -> dict:
    """Execute the 5-step advanced retrieval pipeline.

    1. Translate: LLM extracts StructuredQuery from natural language
    2. Pre-Filter: SQL WHERE on domain/task/quality to narrow candidates
    3. Hybrid Search: Dense (vector) + Sparse (BM25) fused via RRF
    4. Re-rank: LLM cross-encoder scores top candidates by relevance
    5. Map Models: SQL JOIN to fetch fine-tuned models for top datasets (if target=dataset)
    """
    from workflow.dependencies import get_deps

    deps = get_deps()
    query = state.get("query", "")
    target = state.get("target", "dataset")

    if not query:
        return {"results": [], "stage": "retrieval_complete"}

    # Step 1: Query Translation
    structured_query = _translate_query(deps, query, target)

    # Step 1b: Deterministic validation — patch any filters the LLM missed
    structured_query = _validate_numerical_filters(structured_query, query, target)

    # Step 1c: Normalize per-unit size fields into bytes
    structured_query = _normalize_disk_size_to_bytes(structured_query)

    # Step 2: Pre-Filter (SQL WHERE) with progressive relaxation
    candidates = _pre_filter(structured_query, target)

    # Step 3: Hybrid Search (Dense + Sparse + RRF)
    ranked_candidates = _hybrid_search(deps, structured_query.semantic_query, candidates, target)

    # Step 4: Re-rank with LLM cross-encoder
    reranked = _rerank(deps, query, ranked_candidates, target)

    # Step 5: Map models via relational JOIN (only for dataset targets)
    if target == "dataset":
        results = _map_models(reranked)
    else:
        results = reranked  # Models don't need downstream fetching

    logger.info(f"Retrieved {len(results)} {target}s for query: {query[:80]}")

    return {
        "results": results,
        "query": query,
        "stage": "retrieval_complete",
    }


# ---------------------------------------------------------------------------
# Step 1: Query Translation
# ---------------------------------------------------------------------------


def _translate_query(deps, raw_query: str, target: str):
    """Use LLM to extract structured filters from natural language."""
    from domain.schemas import StructuredQuery, ModelStructuredQuery

    if target == "model":
        try:
            structured = deps.model_query_translator_chain.invoke({"query": raw_query})
            logger.info(
                f"Translated model query: semantic='{structured.semantic_query}', "
                f"task={structured.task}, architecture={structured.architecture}, "
                f"author={structured.author}, library_name={structured.library_name}, "
                f"license={structured.license}, language={structured.language}, "
                f"base_model={structured.base_model}, name={structured.name}, "
                f"model_type={structured.model_type}, dataset_name={structured.dataset_name}, "
                f"gated={structured.is_gated}, "
                f"min_downloads={structured.min_downloads}, min_likes={structured.min_likes}, "
                f"min_params={structured.min_parameters}, max_params={structured.max_parameters}, "
                f"min_disk_bytes={structured.min_disk_size_bytes}, "
                f"min_disk_kb={structured.min_disk_size_kb}, min_disk_mb={structured.min_disk_size_mb}, "
                f"min_disk_gb={structured.min_disk_size_gb}, min_disk_tb={structured.min_disk_size_tb}, "
                f"max_disk_bytes={structured.max_disk_size_bytes}, "
                f"max_disk_kb={structured.max_disk_size_kb}, max_disk_mb={structured.max_disk_size_mb}, "
                f"max_disk_gb={structured.max_disk_size_gb}, max_disk_tb={structured.max_disk_size_tb}"
            )
            return structured
        except Exception:
            logger.warning("Model query translation failed, falling back to raw query")
            return ModelStructuredQuery(
                semantic_query=raw_query,
                task=None,
                architecture=None,
                author=None,
                library_name=None,
                license=None,
                language=None,
                base_model=None,
                name=None,
                model_type=None,
                dataset_name=None,
                is_gated=None,
                min_downloads=None,
                min_likes=None,
                min_disk_size_bytes=None,
                min_disk_size_kb=None,
                min_disk_size_mb=None,
                min_disk_size_gb=None,
                min_disk_size_tb=None,
                max_disk_size_bytes=None,
                max_disk_size_kb=None,
                max_disk_size_mb=None,
                max_disk_size_gb=None,
                max_disk_size_tb=None,
                min_parameters=None,
                max_parameters=None,
            )

    # Default: dataset target
    try:
        structured = deps.query_translator_chain.invoke({"query": raw_query})
        logger.info(
            f"Translated dataset query: semantic='{structured.semantic_query}', "
            f"task={structured.task}, language={structured.language}, "
            f"license={structured.license}, author={structured.author}, "
            f"modality={structured.modality}, data_format={structured.data_format}, "
            f"gated={structured.gated}, "
            f"min_disk_bytes={structured.min_disk_size_bytes}, "
            f"min_disk_kb={structured.min_disk_size_kb}, min_disk_mb={structured.min_disk_size_mb}, "
            f"min_disk_gb={structured.min_disk_size_gb}, min_disk_tb={structured.min_disk_size_tb}, "
            f"max_disk_bytes={structured.max_disk_size_bytes}, "
            f"max_disk_kb={structured.max_disk_size_kb}, max_disk_mb={structured.max_disk_size_mb}, "
            f"max_disk_gb={structured.max_disk_size_gb}, max_disk_tb={structured.max_disk_size_tb}, "
            f"min_downloads={structured.min_downloads}, "
            f"min_likes={structured.min_likes}"
        )
        return structured
    except Exception:
        logger.warning("Dataset query translation failed, falling back to raw query")
        return StructuredQuery(
            semantic_query=raw_query,
            task=None,
            language=None,
            license=None,
            author=None,
            data_format=None,
            modality=None,
            size_category=None,
            gated=None,
            min_disk_size_bytes=None,
            min_disk_size_kb=None,
            min_disk_size_mb=None,
            min_disk_size_gb=None,
            min_disk_size_tb=None,
            max_disk_size_bytes=None,
            max_disk_size_kb=None,
            max_disk_size_mb=None,
            max_disk_size_gb=None,
            max_disk_size_tb=None,
            min_downloads=None,
            min_likes=None,
        )


# ---------------------------------------------------------------------------
# Step 1b: Deterministic numerical filter validation
# ---------------------------------------------------------------------------

# Size unit multipliers
_SIZE_UNITS = {
    "b": 1,
    "kb": 1024,
    "mb": 1024 ** 2,
    "gb": 1024 ** 3,
    "tb": 1024 ** 4,
}

# Parameter unit multipliers
_PARAM_UNITS = {
    "k": 1_000,
    "m": 1_000_000,
    "b": 1_000_000_000,
    "t": 1_000_000_000_000,
}

# Patterns for "above/over/more/greater/bigger/larger/at least X [unit]"
_MIN_KEYWORDS = r"(?:above|over|more\s+than|greater\s+than|bigger\s+than|larger\s+than|at\s+least|exceeding|exceed)"
# Patterns for "below/under/less/smaller/at most/no more than X [unit]"
_MAX_KEYWORDS = r"(?:below|under|less\s+than|smaller\s+than|at\s+most|no\s+more\s+than|up\s+to)"

# Regex for disk size: e.g. "above 190GB", "smaller than 500 MB"
# MAX_KEYWORDS first so "no more than" is matched before "more than"
_SIZE_PATTERN = re.compile(
    rf"({_MAX_KEYWORDS}|{_MIN_KEYWORDS})\s+(\d+(?:\.\d+)?)\s*(tb|gb|mb|kb|b)\b",
    re.IGNORECASE,
)

# Regex for parameter count: e.g. "more than 7B parameters", "under 1B params"
# The unit letter must NOT be followed by 'b' (which would indicate a size unit
# like MB/GB/KB/TB) and the word "param(eter)(s)" must appear.
_PARAM_PATTERN = re.compile(
    rf"({_MAX_KEYWORDS}|{_MIN_KEYWORDS})\s+(\d+(?:\.\d+)?)\s*(t|b|m|k)(?!b)\s*param(?:eter)?s?",
    re.IGNORECASE,
)

# Regex for downloads: e.g. "more than 5000 downloads", "above 10k downloads"
_DOWNLOAD_PATTERN = re.compile(
    rf"({_MAX_KEYWORDS}|{_MIN_KEYWORDS})\s+(\d+(?:\.\d+)?)\s*(k|m)?\s*downloads?",
    re.IGNORECASE,
)

# Regex for likes: e.g. "more than 100 likes", "above 50 likes"
_LIKES_PATTERN = re.compile(
    rf"({_MAX_KEYWORDS}|{_MIN_KEYWORDS})\s+(\d+(?:\.\d+)?)\s*(k|m)?\s*likes?",
    re.IGNORECASE,
)

_IS_MAX_RE = re.compile(_MAX_KEYWORDS, re.IGNORECASE)


def _is_min_direction(direction: str) -> bool:
    """Return True if the direction word implies a minimum (>=) filter.

    Checks max patterns first to avoid 'no more than' being misclassified
    as 'more than'.
    """
    if _IS_MAX_RE.search(direction):
        return False
    return True


def _parse_size_bytes(value: float, unit: str) -> int:
    """Convert a numeric value + unit string to bytes."""
    multiplier = _SIZE_UNITS.get(unit.lower(), 1)
    return int(value * multiplier)


def _parse_param_count(value: float, unit: str) -> int:
    """Convert a numeric value + unit (B/M/K/T) to parameter count."""
    multiplier = _PARAM_UNITS.get(unit.lower(), 1)
    return int(value * multiplier)


def _parse_count(value: float, unit: str | None) -> int:
    """Convert a numeric value + optional k/m unit to integer count."""
    if unit:
        multiplier = {"k": 1_000, "m": 1_000_000}.get(unit.lower(), 1)
    else:
        multiplier = 1
    return int(value * multiplier)


def _validate_numerical_filters(structured_query, raw_query: str, target: str):
    """Deterministic post-processing to catch numerical filters the LLM missed.

    Scans the raw user query with regex patterns and patches any None fields
    on the structured query. This is a safety net — it never overrides values
    the LLM already set.
    """
    patched = False

    # --- Disk size ---
    for m in _SIZE_PATTERN.finditer(raw_query):
        direction, value_str, unit = m.group(1), m.group(2), m.group(3)
        size_bytes = _parse_size_bytes(float(value_str), unit)
        if _is_min_direction(direction):
            if getattr(structured_query, "min_disk_size_bytes", None) is None:
                structured_query.min_disk_size_bytes = size_bytes
                patched = True
        else:
            if getattr(structured_query, "max_disk_size_bytes", None) is None:
                structured_query.max_disk_size_bytes = size_bytes
                patched = True

    # --- Parameters (model target only) ---
    if target == "model":
        for m in _PARAM_PATTERN.finditer(raw_query):
            direction, value_str, unit = m.group(1), m.group(2), m.group(3)
            count = _parse_param_count(float(value_str), unit)
            if _is_min_direction(direction):
                if getattr(structured_query, "min_parameters", None) is None:
                    structured_query.min_parameters = count
                    patched = True
            else:
                if getattr(structured_query, "max_parameters", None) is None:
                    structured_query.max_parameters = count
                    patched = True

    # --- Downloads ---
    for m in _DOWNLOAD_PATTERN.finditer(raw_query):
        direction, value_str, unit = m.group(1), m.group(2), m.group(3)
        count = _parse_count(float(value_str), unit)
        if _is_min_direction(direction):
            if getattr(structured_query, "min_downloads", None) is None:
                structured_query.min_downloads = count
                patched = True

    # --- Likes ---
    for m in _LIKES_PATTERN.finditer(raw_query):
        direction, value_str, unit = m.group(1), m.group(2), m.group(3)
        count = _parse_count(float(value_str), unit)
        if _is_min_direction(direction):
            if getattr(structured_query, "min_likes", None) is None:
                structured_query.min_likes = count
                patched = True

    if patched:
        logger.info(
            f"Deterministic validation patched filters: "
            f"min_disk={getattr(structured_query, 'min_disk_size_bytes', None)}, "
            f"max_disk={getattr(structured_query, 'max_disk_size_bytes', None)}, "
            f"min_downloads={getattr(structured_query, 'min_downloads', None)}, "
            f"min_likes={getattr(structured_query, 'min_likes', None)}, "
            f"min_params={getattr(structured_query, 'min_parameters', None)}, "
            f"max_params={getattr(structured_query, 'max_parameters', None)}"
        )

    return structured_query


# ---------------------------------------------------------------------------
# Step 1c: Normalize per-unit disk size fields into bytes
# ---------------------------------------------------------------------------

_UNIT_TO_BYTES = {
    "kb": 1024,
    "mb": 1024 ** 2,
    "gb": 1024 ** 3,
    "tb": 1024 ** 4,
}


def _normalize_disk_size_to_bytes(structured_query):
    """Convert per-unit disk size fields (kb, mb, gb, tb) into bytes.

    After this call, ``min_disk_size_bytes`` and ``max_disk_size_bytes``
    hold the final value in bytes.  The per-unit fields are consumed and
    cleared so downstream code only needs to check the bytes fields.
    """
    # --- min ---
    for unit, multiplier in _UNIT_TO_BYTES.items():
        field = f"min_disk_size_{unit}"
        value = getattr(structured_query, field, None)
        if value is not None:
            structured_query.min_disk_size_bytes = int(value * multiplier)
            setattr(structured_query, field, None)
            logger.info(
                f"Normalized min_disk_size_{unit}={value} → "
                f"min_disk_size_bytes={structured_query.min_disk_size_bytes}"
            )
            break  # only one unit should be set

    # --- max ---
    for unit, multiplier in _UNIT_TO_BYTES.items():
        field = f"max_disk_size_{unit}"
        value = getattr(structured_query, field, None)
        if value is not None:
            structured_query.max_disk_size_bytes = int(value * multiplier)
            setattr(structured_query, field, None)
            logger.info(
                f"Normalized max_disk_size_{unit}={value} → "
                f"max_disk_size_bytes={structured_query.max_disk_size_bytes}"
            )
            break  # only one unit should be set

    return structured_query


# ---------------------------------------------------------------------------
# Step 2: Pre-Filtering (SQL WHERE) with progressive relaxation
# ---------------------------------------------------------------------------

# Per-unit size fields that are consumed by normalization — skip when counting
_PER_UNIT_SIZE_FIELDS = frozenset({
    "min_disk_size_kb", "min_disk_size_mb", "min_disk_size_gb", "min_disk_size_tb",
    "max_disk_size_kb", "max_disk_size_mb", "max_disk_size_gb", "max_disk_size_tb",
})


def _count_active_filters(structured_query) -> int:
    """Count non-null filter fields on a structured query.

    Excludes ``semantic_query`` (always present) and per-unit size fields
    (consumed by normalization before pre-filtering).
    """
    skip = {"semantic_query"} | _PER_UNIT_SIZE_FIELDS
    count = 0
    for field_name in type(structured_query).model_fields:
        if field_name in skip:
            continue
        if getattr(structured_query, field_name, None) is not None:
            count += 1
    return count


def _relax_query(structured_query, fields_to_drop: list[str]):
    """Return a copy of *structured_query* with the specified fields set to None.

    Uses Pydantic ``model_copy(update=...)`` so the original is not mutated.
    """
    updates = {f: None for f in fields_to_drop if f in type(structured_query).model_fields}
    return structured_query.model_copy(update=updates)


def _pre_filter(structured_query, target: str) -> list:
    """Apply SQL WHERE clauses with progressive relaxation.

    Runs the full-filter query first.  If fewer than ``_MIN_CANDIDATES``
    are returned **and** there are active filters, progressively drops
    filter tiers (least important first) and retries.
    """
    candidates = _execute_pre_filter_query(structured_query, target)

    active_count = _count_active_filters(structured_query)
    if len(candidates) >= _MIN_CANDIDATES or active_count == 0:
        logger.info(f"Pre-filter returned {len(candidates)} candidates (no relaxation needed)")
        return candidates

    drop_tiers = _MODEL_FILTER_DROP_TIERS if target == "model" else _DATASET_FILTER_DROP_TIERS
    relaxed_query = structured_query

    for tier_index, tier_fields in enumerate(drop_tiers):
        tier_has_active = any(
            getattr(relaxed_query, f, None) is not None
            for f in tier_fields
            if f in type(relaxed_query).model_fields
        )
        if not tier_has_active:
            continue

        relaxed_query = _relax_query(relaxed_query, tier_fields)
        candidates = _execute_pre_filter_query(relaxed_query, target)

        logger.info(
            f"Relaxation tier {tier_index + 1}: dropped {tier_fields}, "
            f"got {len(candidates)} candidates"
        )

        if len(candidates) >= _MIN_CANDIDATES:
            return candidates

    logger.info(f"All relaxation tiers exhausted, returning {len(candidates)} candidates")
    return candidates


def _execute_pre_filter_query(structured_query, target: str) -> list:
    """Execute a single pre-filter query against the database.

    Separated from ``_pre_filter`` so the relaxation loop can call it
    multiple times with progressively loosened queries.
    """
    try:
        from infrastructure.database.repository import (
            search_datasets_filtered,
            search_models_filtered,
        )
        from infrastructure.database.connection import get_session

        session = get_session()
        try:
            if target == "model":
                rows = search_models_filtered(
                    session,
                    structured_query=structured_query,
                    limit=_CANDIDATE_POOL_SIZE,
                )
                candidates = [
                    {
                        "db_id": row.id,
                        "hf_id": row.hf_id,
                        "name": row.name,
                        "summary": row.summary or "",
                        "architecture": row.architecture or "",
                        "base_model": row.base_model or "",
                        "author": row.author or "",
                        "pipeline_tag": row.pipeline_tag or "",
                        "license": row.license or "",
                        "languages": row.languages or "[]",
                        "downloads": row.downloads or 0,
                        "likes": row.likes or 0,
                        "disk_size_bytes": row.disk_size_bytes,
                        "parameters": row.parameters,
                        "intended_uses": row.intended_uses or "[]",
                        "limitations": row.limitations or "[]",
                        "training_parameters": row.training_parameters,
                        "evaluation_results": row.evaluation_results,
                        "model_type": row.model_type or "",
                        "datasets": row.datasets or "[]",
                    }
                    for row in rows
                ]
            else:
                rows = search_datasets_filtered(
                    session,
                    structured_query=structured_query,
                    limit=_CANDIDATE_POOL_SIZE,
                )
                candidates = [
                    {
                        "db_id": row.id,
                        "hf_id": row.hf_id,
                        "name": row.name,
                        "summary": row.summary or "",
                        "task_categories": row.task_categories or "[]",
                        "languages": row.languages or "[]",
                        "license": row.license or "",
                        "downloads": row.downloads or 0,
                        "likes": row.likes or 0,
                        "homepage_url": row.homepage_url,
                        "repository_url": row.repository_url,
                        "paper_url": row.paper_url,
                        "data_splits": row.data_splits or "[]",
                        "data_fields": row.data_fields or "[]",
                        "token_count": row.token_count,
                        "number_of_instances": row.number_of_instances,
                        "source_data": row.source_data or "[]",
                        "processing_steps": row.processing_steps or "[]",
                        "has_human_annotations": row.has_human_annotations,
                        "personal_and_sensitive_info": row.personal_and_sensitive_info,
                        "biases_and_limitations": row.biases_and_limitations,
                        "citation": row.citation,
                    }
                    for row in rows
                ]
            logger.info(f"Pre-filter query returned {len(candidates)} candidates")
            return candidates
        finally:
            session.close()
    except Exception:
        logger.exception("Pre-filter query execution failed")
        return []


# ---------------------------------------------------------------------------
# Step 3: Hybrid Search (Dense + Sparse + RRF)
# ---------------------------------------------------------------------------


def _hybrid_search(deps, semantic_query: str, candidates: list, target: str) -> list:
    """Combine Dense (vector) and Sparse (BM25) search via RRF fusion."""
    if not candidates:
        logger.info("No pre-filtered candidates — returning empty results")
        return []

    # Dense ranking: vectorstore similarity on the semantic query
    dense_ranks = _dense_rank(deps, semantic_query, candidates, target)

    # Sparse ranking: BM25 keyword match on summaries
    sparse_ranks = _sparse_rank(semantic_query, candidates)

    # Reciprocal Rank Fusion
    fused_scores: dict[str, float] = {}
    for hf_id, rank in dense_ranks.items():
        fused_scores[hf_id] = fused_scores.get(hf_id, 0) + 1.0 / (_RRF_K + rank)
    for hf_id, rank in sparse_ranks.items():
        fused_scores[hf_id] = fused_scores.get(hf_id, 0) + 1.0 / (_RRF_K + rank)

    # Sort by fused score descending, take top pool
    sorted_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)
    candidate_map = {c["hf_id"]: c for c in candidates}

    # Deduplicate by hf_id (in case pre-filter returned near-dupes)
    ranked = []
    seen = set()
    for hf_id in sorted_ids:
        if hf_id in candidate_map and hf_id not in seen:
            seen.add(hf_id)
            ranked.append(candidate_map[hf_id])
    logger.info(f"Hybrid search fused {len(ranked)} candidates")
    return ranked[:_CANDIDATE_POOL_SIZE]


def _dense_rank(deps, semantic_query: str, candidates: list, target: str) -> dict[str, int]:
    """Rank candidates by vector similarity to the query."""
    try:
        vs = deps.model_vectorstore if target == "model" else deps.vectorstore
        docs = vs.similarity_search(semantic_query, k=_CANDIDATE_POOL_SIZE)
        candidate_ids = {c["hf_id"] for c in candidates}
        ranks = {}
        rank = 1
        for doc in docs:
            hf_id = (doc.metadata or {}).get("hf_id", "")
            if hf_id in candidate_ids:
                ranks[hf_id] = rank
                rank += 1
        # Assign worst rank to candidates not in vector results
        for c in candidates:
            if c["hf_id"] not in ranks:
                ranks[c["hf_id"]] = rank
                rank += 1
        return ranks
    except Exception:
        logger.warning("Dense ranking failed, assigning equal ranks")
        return {c["hf_id"]: i + 1 for i, c in enumerate(candidates)}


def _sparse_rank(semantic_query: str, candidates: list) -> dict[str, int]:
    """Rank candidates by BM25 keyword relevance on summaries."""
    try:
        corpus = [f"{c['name']} {c['summary']}" for c in candidates]
        tokenized_corpus = [doc.lower().split() for doc in corpus]
        tokenized_query = semantic_query.lower().split()

        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(tokenized_query)

        # Sort by BM25 score descending → assign ranks
        scored_pairs = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return {c["hf_id"]: rank + 1 for rank, (c, _) in enumerate(scored_pairs)}
    except Exception:
        logger.warning("BM25 ranking failed, assigning equal ranks")
        return {c["hf_id"]: i + 1 for i, c in enumerate(candidates)}


# ---------------------------------------------------------------------------
# Step 4: Re-ranking (LLM cross-encoder)
# ---------------------------------------------------------------------------


def _rerank(deps, raw_query: str, candidates: list, target: str) -> list:
    """Use LLM to score and re-rank candidates by logical relevance."""
    if not candidates or len(candidates) <= _TOP_K:
        return candidates[:_TOP_K]

    try:
        # Build candidate descriptions for the LLM
        if target == "model":
            candidate_text = "\n".join(
                f"{i + 1}. [{c['hf_id']}] "
                f"Architecture: {c.get('architecture', '')}, "
                f"Task: {c.get('pipeline_tag', '')}, "
                f"License: {c.get('license', '')}, "
                f"Languages: {c.get('languages', '[]')}, "
                f"Base model: {c.get('base_model', '')}, "
                f"Summary: {c.get('summary', '')[:200]}"
                for i, c in enumerate(candidates)
            )
        else:
            candidate_text = "\n".join(
                f"{i + 1}. [{c['hf_id']}] Tasks: {c.get('task_categories', '[]')}, "
                f"Languages: {c.get('languages', '[]')}, "
                f"Summary: {c['summary'][:200]}"
                for i, c in enumerate(candidates)
            )

        response = deps.reranker_chain.invoke({
            "query": raw_query,
            "candidates": candidate_text,
        })

        scores = json.loads(response.strip())
        if not isinstance(scores, list) or len(scores) != len(candidates):
            logger.warning("Reranker returned invalid scores, keeping original order")
            return candidates[:_TOP_K]

        # Pair candidates with scores and sort descending
        scored = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        # Deduplicate by hf_id after re-ranking
        reranked = []
        seen = set()
        for c, _ in scored:
            if c["hf_id"] not in seen:
                seen.add(c["hf_id"])
                reranked.append(c)
            if len(reranked) >= _TOP_K:
                break
        logger.info(
            f"Re-ranked {len(candidates)} → top {_TOP_K}: "
            f"{[c['hf_id'] for c in reranked]}"
        )
        return reranked

    except Exception:
        logger.warning("Re-ranking failed, keeping hybrid search order")
        return candidates[:_TOP_K]


# ---------------------------------------------------------------------------
# Step 5: Relational Model Mapping
# ---------------------------------------------------------------------------


def _map_models(candidates: list) -> list:
    """Fetch linked models for each dataset via SQL JOIN."""
    db_ids = [c["db_id"] for c in candidates if c.get("db_id") is not None]

    models_map: dict[int, list[dict]] = {}
    if db_ids:
        try:
            from infrastructure.database.repository import get_models_for_datasets
            from infrastructure.database.connection import get_session

            session = get_session()
            try:
                models_map = get_models_for_datasets(session, db_ids)
            finally:
                session.close()
        except Exception:
            logger.exception("Model mapping failed")

    results = []
    for c in candidates:
        linked_models = models_map.get(c.get("db_id"), [])
        results.append({
            "hf_id": c["hf_id"],
            "summary": c.get("summary", ""),
            "task_categories": c.get("task_categories", "[]"),
            "languages": c.get("languages", "[]"),
            "license": c.get("license", ""),
            "downloads": c.get("downloads", 0),
            "likes": c.get("likes", 0),
            "homepage_url": c.get("homepage_url"),
            "repository_url": c.get("repository_url"),
            "paper_url": c.get("paper_url"),
            "data_splits": c.get("data_splits", "[]"),
            "data_fields": c.get("data_fields", "[]"),
            "token_count": c.get("token_count"),
            "number_of_instances": c.get("number_of_instances"),
            "source_data": c.get("source_data", "[]"),
            "processing_steps": c.get("processing_steps", "[]"),
            "has_human_annotations": c.get("has_human_annotations"),
            "personal_and_sensitive_info": c.get("personal_and_sensitive_info"),
            "biases_and_limitations": c.get("biases_and_limitations"),
            "citation": c.get("citation"),
            "models": linked_models,
        })

    total_models = sum(len(r["models"]) for r in results)
    logger.info(f"Mapped {total_models} models across {len(results)} datasets")
    return results


retrieval_node = RunnableLambda(_retrieve)
