"""Wiki retriever node — fetches Wikipedia articles and caches them in Chroma."""

import hashlib

from langchain_core.runnables import RunnableLambda

from workflow.dependencies import deps
from core.logger import get_logger

logger = get_logger(__name__)


def _wiki_retrieve(state: dict) -> dict:
    """Extract topic via structured output, fetch from Wikipedia, cache in Chroma."""
    from infrastructure.llm.chains import topic_extractor

    extracted = topic_extractor.invoke(
        f"Extract the main topic from this question, suitable for a Wikipedia search: {state['question']}"
    )
    topic = extracted.topic
    logger.debug(f"Wikipedia search topic: {topic}")

    docs = deps.wiki_retriever.invoke(topic)

    # Extract text from Wikipedia docs
    context = "\n\n".join([doc.page_content for doc in docs])

    # Generate deterministic id based on the user's string question
    question_hash = hashlib.md5(state["question"].encode("utf-8")).hexdigest()

    # Embed the user question
    embedded_question = deps.embeddings.embed_documents([state["question"]])

    # Store query and attach context as metadata
    deps.vectorstore._collection.add(
        ids=[question_hash],
        embeddings=embedded_question,
        documents=[state["question"]],
        metadatas=[{"context": context}],
    )
    logger.debug("Saved question to Chroma cache with Wikipedia context")

    return {"context": context}


wiki_retrieve_node = RunnableLambda(_wiki_retrieve)
