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
    huggingface_token: str = Field(..., description="HuggingFace Hub API token")

    # Database
    database_url: str = Field(
        ..., description="PostgreSQL connection string for relational + vector storage"
    )

    # Model settings
    llm_model: str = "gemini-flash-latest"
    llm_temperature: float = 0.3

    # Embeddings
    embedding_model: str = "models/gemini-embedding-001"

    # Context reduction
    context_token_limit: int = 4000

    # Ingestion
    ingestion_batch_size: int = 50

    # Logging
    log_level: str = "INFO"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
