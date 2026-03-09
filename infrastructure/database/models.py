"""SQLAlchemy table definitions — datasets, models, dataset_model_links.

Uses the Declarative Base pattern for ORM models. The `embedding` column
uses pgvector's VECTOR type for semantic search.
"""

from sqlalchemy import Column, Integer, BigInteger, String, Float, ForeignKey, Text, Boolean, DateTime, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, relationship
from pgvector.sqlalchemy import Vector


class Base(DeclarativeBase):
    """Base class for all ORM models."""

    pass


class Dataset(Base):
    """Relational record for a HuggingFace dataset."""

    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    hf_id = Column(String, unique=True, nullable=False, index=True)
    name = Column(String, nullable=False)
    summary = Column(Text, nullable=True)
    # --- Flattened from ExtractedDatasetProfile (LLM-extracted) ---
    homepage_url = Column(String, nullable=True)
    repository_url = Column(String, nullable=True)
    paper_url = Column(String, nullable=True)
    data_splits = Column(Text, nullable=True)  # JSON-encoded list
    data_fields = Column(Text, nullable=True)  # JSON-encoded list
    token_count = Column(String, nullable=True)
    number_of_instances = Column(String, nullable=True)
    source_data = Column(Text, nullable=True)  # JSON-encoded list
    processing_steps = Column(Text, nullable=True)  # JSON-encoded list
    has_human_annotations = Column(Boolean, nullable=True)
    personal_and_sensitive_info = Column(Text, nullable=True)
    biases_and_limitations = Column(Text, nullable=True)
    citation = Column(Text, nullable=True)
    # --- API-sourced metadata (populated during ingestion) ---
    downloads = Column(Integer, default=0)
    likes = Column(Integer, default=0)
    author = Column(String, nullable=True)
    pretty_name = Column(String, nullable=True)
    tags = Column(Text, nullable=True)  # JSON-encoded list of tags
    task_categories = Column(Text, nullable=True)  # JSON-encoded list from HF API
    license = Column(String, nullable=True)  # from card_data.license
    languages = Column(Text, nullable=True)  # JSON-encoded list from card_data.language
    size_category = Column(String, nullable=True)  # from tags "size_categories:*"
    data_format = Column(String, nullable=True)  # from tags "format:*"
    modality = Column(String, nullable=True)  # from tags "modality:*" (text, image, audio, video)
    disk_size_bytes = Column(BigInteger, nullable=True)  # from usedStorage
    created_at = Column(DateTime(timezone=True), nullable=True)
    gated = Column(Boolean, default=False)
    embedding = Column(Vector(3072), nullable=True)

    model_links = relationship("DatasetModelLink", back_populates="dataset")


class Model(Base):
    """Relational record for a HuggingFace model."""

    __tablename__ = "models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    hf_id = Column(String, unique=True, nullable=False, index=True)
    name = Column(String, nullable=False)
    # --- Flattened from ExtractedModelProfile (LLM-extracted) ---
    summary = Column(Text, nullable=True)  # from profile description
    intended_uses = Column(Text, nullable=True)  # JSON-encoded list
    limitations = Column(Text, nullable=True)  # JSON-encoded list
    training_parameters = Column(Text, nullable=True)
    evaluation_results = Column(Text, nullable=True)
    # --- API-sourced metadata (populated during lineage fetching) ---
    architecture = Column(String, nullable=True)
    base_model = Column(String, nullable=True)
    author = Column(String, nullable=True)
    downloads = Column(Integer, default=0)
    likes = Column(Integer, default=0)
    library_name = Column(String, nullable=True)
    tags = Column(Text, nullable=True)  # JSON-encoded list of tags
    pipeline_tag = Column(String, nullable=True)
    license = Column(String, nullable=True)  # from tags "license:*"
    languages = Column(Text, nullable=True)  # JSON-encoded list from tags (ISO 639-1 codes)
    created_at = Column(DateTime(timezone=True), nullable=True)
    gated = Column(Boolean, default=False)
    embedding = Column(Vector(3072), nullable=True)
    disk_size_bytes = Column(BigInteger, nullable=True)
    parameters = Column(BigInteger, nullable=True)
    model_type = Column(String, nullable=True)  # e.g. "bert", "t5", "llama" (from config.model_type)
    datasets = Column(Text, nullable=True)  # JSON-encoded list of training dataset IDs

    dataset_links = relationship("DatasetModelLink", back_populates="model")


class DatasetModelLink(Base):
    """Many-to-many link between datasets and downstream models."""

    __tablename__ = "dataset_model_links"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    model_id = Column(Integer, ForeignKey("models.id"), nullable=False)

    dataset = relationship("Dataset", back_populates="model_links")
    model = relationship("Model", back_populates="dataset_links")

    __table_args__ = (
        UniqueConstraint("dataset_id", "model_id", name="uq_dataset_model"),
    )
