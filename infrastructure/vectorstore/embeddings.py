"""Embedding service — Google Generative AI embeddings for retrieval queries."""

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from core.config import settings

query_embeddings = GoogleGenerativeAIEmbeddings(
    model=settings.embedding_model, task_type="retrieval_query"
)
