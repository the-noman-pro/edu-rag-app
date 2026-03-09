"""Vector store service — pgvector setup for semantic search."""

from langchain_postgres import PGVector

from core.config import settings
from infrastructure.vectorstore.embeddings import query_embeddings

vectorstore = PGVector(
    embeddings=query_embeddings,
    collection_name="dataset_embeddings",
    connection=settings.database_url,
    use_jsonb=True,
)

model_vectorstore = PGVector(
    embeddings=query_embeddings,
    collection_name="model_embeddings",
    connection=settings.database_url,
    use_jsonb=True,
)
