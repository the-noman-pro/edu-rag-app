"""Wikipedia retriever service."""

from langchain_community.retrievers import WikipediaRetriever

from core.config import settings

wiki_retriever = WikipediaRetriever(
    top_k_results=settings.wiki_top_k_results,
    doc_content_chars_max=settings.wiki_doc_content_chars_max,
)
