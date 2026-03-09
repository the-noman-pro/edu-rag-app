"""Dependency container — central registry for all injectable services.

Nodes receive dependencies through this container rather than importing
globals directly. This makes unit testing trivial: just swap the container
with mocks before invoking the graph.

The `deps` singleton is built lazily via `get_deps()` to avoid import-time
side effects (env validation, DB connections) during test collection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Dependencies:
    """Holds references to all external services used by workflow nodes."""

    llm: Any = None
    hf_client: Any = None
    vectorstore: Any = None
    model_vectorstore: Any = None
    embeddings: Any = None
    db_connection: Any = None
    profiler_chain: Any = None
    data_extractor_chain: Any = None
    model_extractor_chain: Any = None
    query_translator_chain: Any = None
    model_query_translator_chain: Any = None
    reranker_chain: Any = None

    @classmethod
    def from_defaults(cls) -> "Dependencies":
        """Build the real dependency container from configured services."""
        from infrastructure.llm.client import llm
        from infrastructure.tools.huggingface import hf_client
        from infrastructure.vectorstore.pgvector import vectorstore, model_vectorstore
        from infrastructure.vectorstore.embeddings import query_embeddings
        from infrastructure.database.connection import db
        from infrastructure.llm.chains import (
            data_extractor_chain,
            model_extractor_chain,
            query_translator_chain,
            model_query_translator_chain,
            reranker_chain,
        )

        return cls(
            llm=llm,
            hf_client=hf_client,
            vectorstore=vectorstore,
            model_vectorstore=model_vectorstore,
            embeddings=query_embeddings,
            db_connection=db,
            data_extractor_chain=data_extractor_chain,
            model_extractor_chain=model_extractor_chain,
            query_translator_chain=query_translator_chain,
            model_query_translator_chain=model_query_translator_chain,
            reranker_chain=reranker_chain,
        )


# Module-level singleton — populated lazily, patchable in tests.
deps: Dependencies | None = None


def get_deps() -> Dependencies:
    """Return the dependency singleton, building it on first call."""
    global deps
    if deps is None:
        deps = Dependencies.from_defaults()
    return deps
