"""Application configuration — validated via pydantic-settings.

load_dotenv() is called first to populate os.environ, which LangChain
reads directly for GOOGLE_API_KEY and LANGCHAIN_* variables.
pydantic-settings then provides typed, validated access to the same values.
"""

from dotenv import load_dotenv
from pydantic_settings import BaseSettings
from pydantic import Field

load_dotenv()


class Settings(BaseSettings):
    """Validated application settings loaded from environment variables / .env file."""

    # API Keys
    google_api_key: str = Field(..., description="Google API key for Gemini")

    # Model settings
    llm_model: str = "gemini-flash-latest"
    llm_temperature: float = 0.3

    # Wikipedia retriever settings
    wiki_top_k_results: int = 2
    wiki_doc_content_chars_max: int = 2000

    # Embeddings
    embedding_model: str = "models/gemini-embedding-001"

    # Chroma settings
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "edu_rag"

    # Cache similarity threshold (cosine distance — lower is more similar)
    cache_distance_threshold: float = 0.25

    # Text splitter settings
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Logging
    log_level: str = "INFO"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
