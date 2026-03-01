"""Dependency container — central registry for all injectable services.

Nodes receive dependencies through this container rather than importing
globals directly. This makes unit testing trivial: just swap the container
with mocks before invoking the graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Dependencies:
    """Holds references to all external services used by workflow nodes."""

    llm: Any = None
    wiki_retriever: Any = None
    vectorstore: Any = None
    embeddings: Any = None
    answer_chain: Any = None

    @classmethod
    def from_defaults(cls) -> "Dependencies":
        """Build the real dependency container from configured services."""
        from infrastructure.llm.client import llm
        from infrastructure.tools.wikipedia import wiki_retriever
        from infrastructure.vectorstore.chroma import chroma_db
        from infrastructure.vectorstore.embeddings import query_embeddings
        from infrastructure.llm.chains import answer_chain

        return cls(
            llm=llm,
            wiki_retriever=wiki_retriever,
            vectorstore=chroma_db,
            embeddings=query_embeddings,
            answer_chain=answer_chain,
        )


# Module-level singleton — nodes import this.
deps = Dependencies.from_defaults()
