"""Vector store service — Chroma DB setup for semantic caching."""

from langchain_chroma import Chroma

from core.config import settings
from infrastructure.vectorstore.embeddings import query_embeddings

chroma_db = Chroma(
    collection_name=settings.chroma_collection_name,
    embedding_function=query_embeddings,
    persist_directory=settings.chroma_persist_dir,
    collection_metadata={"hnsw:space": "cosine"},
)
