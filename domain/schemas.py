"""Structured output schemas for the Data Extraction Agent.

Slimmed schema — only fields that CANNOT be sourced from the HuggingFace API.
API-sourced fields (name, license, languages, tasks, disk_size, data_format)
are stored in dedicated DB columns populated during ingestion.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class DatasetURLs(BaseModel):
    homepage_url: Optional[str] = Field(
        None, description="Homepage URL. Return null if not present."
    )
    repository_url: Optional[str] = Field(
        None, description="Repository URL. Return null if not present."
    )
    paper_url: Optional[str] = Field(
        None, description="Paper URL. Return null if not present."
    )


class DatasetStructure(BaseModel):
    data_splits: List[str] = Field(
        default_factory=list,
        description="Data splits like train, test, validation. Do not extract table headers.",
    )
    data_fields: List[str] = Field(
        default_factory=list, description="Columns, features, or schema lists."
    )


class Statistics(BaseModel):
    token_count: Optional[str] = Field(
        None,
        description="Total number of tokens (e.g., '1.3 Trillion tokens'). DO NOT put byte sizes here.",
    )
    number_of_instances: Optional[str] = Field(
        None, description="Number of rows, examples, or documents."
    )


class CreationAndCuration(BaseModel):
    source_data: List[str] = Field(
        default_factory=list, description="Explicitly stated sources of the data."
    )
    processing_steps: List[str] = Field(
        default_factory=list,
        description="Steps *actually applied* to process the data. Do not extract instructions intended for users.",
    )
    has_human_annotations: Optional[bool] = Field(
        None,
        description="True if manually labeled by humans. False if synthetic/auto-labeled. Null if unstated.",
    )


class Considerations(BaseModel):
    personal_and_sensitive_info: Optional[str] = Field(
        None, description="Information regarding PII. Null if missing."
    )
    biases_and_limitations: Optional[str] = Field(
        None, description="Details on biases or limitations. Null if missing."
    )


class ExtractedDatasetProfile(BaseModel):
    """Schema for strict, literal extraction of dataset READMEs.

    Only contains fields that require LLM reading of the README text.
    API-sourceable fields (name, license, languages, tasks, disk_size,
    data_format) are handled separately during ingestion.
    """

    description: Optional[str] = Field(
        None, description="A concise summary of the dataset. Return null if missing."
    )
    urls: Optional[DatasetURLs] = Field(None)
    dataset_structure: DatasetStructure = Field(default_factory=DatasetStructure)
    statistics: Statistics = Field(default_factory=Statistics)
    creation_and_curation: CreationAndCuration = Field(default_factory=CreationAndCuration)
    considerations: Considerations = Field(default_factory=Considerations)
    citation: Optional[str] = Field(
        None, description="Raw BibTeX citation block. Null if missing."
    )


class ExtractedModelProfile(BaseModel):
    """Schema for strict, literal extraction of model READMEs.
    
    Extracts deep metadata details that are not available directly
    from the HuggingFace API JSON responses.
    """
    
    description: Optional[str] = Field(
        None, description="A concise summary of what the model is."
    )
    intended_uses: List[str] = Field(
        default_factory=list, description="What the model is designed to do."
    )
    limitations: List[str] = Field(
        default_factory=list, description="Known limitations or biases of the model."
    )
    training_parameters: Optional[str] = Field(
        None, description="Hardware used, epochs, learning rate, or batch size if available."
    )
    evaluation_results: Optional[str] = Field(
        None, description="Any mentioned metrics (e.g., accuracy against benchmarks)."
    )
    license: Optional[str] = Field(
        None, description="The exact license type if mentioned in text."
    )


class StructuredQuery(BaseModel):
    """Schema for LLM-driven query translation.

    The query translator extracts structured filters from a natural language
    question, enabling pre-filtering before vector search.  Every filterable
    Dataset column has a corresponding field here.  Unmentioned filters MUST
    be null so the SQL pre-filter ignores them.
    """

    semantic_query: str = Field(
        ...,
        description="The core semantic search intent, stripped of all filter phrases.",
    )

    # --- Text / categorical filters ---
    task: Optional[str] = Field(
        None,
        description=(
            "ML task category (e.g., 'text-classification', 'translation'). "
            "Must be mapped to an exact HuggingFace task slug. Null if not mentioned."
        ),
    )
    language: Optional[str] = Field(
        None,
        description="Language filter (e.g., 'English', 'Chinese', 'ar'). Null if not mentioned.",
    )
    license: Optional[str] = Field(
        None,
        description=(
            "License type (e.g., 'mit', 'apache-2.0', 'cc-by-4.0'). "
            "If user says 'open' or 'permissive', use 'mit'. Null if not mentioned."
        ),
    )
    author: Optional[str] = Field(
        None,
        description="Dataset author or organisation (e.g., 'huggingface', 'google'). Null if not mentioned.",
    )
    data_format: Optional[str] = Field(
        None,
        description="Data format (e.g., 'parquet', 'json', 'csv', 'arrow'). Null if not mentioned.",
    )
    modality: Optional[str] = Field(
        None,
        description="Data modality (e.g., 'text', 'image', 'audio', 'video', 'tabular'). Null if not mentioned.",
    )
    size_category: Optional[str] = Field(
        None,
        description=(
            "HuggingFace size bucket tag (e.g., 'n<1K', '1K<n<10K', '10K<n<100K', "
            "'100K<n<1M', '1M<n<10M', '10M<n<100M', '100M<n<1B', '1B<n<10B', 'n>10B'). "
            "Null if not mentioned."
        ),
    )
    gated: Optional[bool] = Field(
        None,
        description="True if user wants gated/private datasets, False if user wants open/public. Null if not mentioned.",
    )

    # --- Numerical range filters (disk size — per-unit) ---
    min_disk_size_bytes: Optional[int] = Field(
        None,
        description="Minimum size in raw bytes. Use ONLY if the user specifies bytes explicitly or uses a unit not in {KB, MB, GB, TB}. "
        "If user says 'large' without a number, set to 1073741824 (1 GB equivalent). "
        "If user says 'very large' or 'huge', set to 10737418240 (10 GB equivalent). Null if not mentioned.",
    )
    min_disk_size_kb: Optional[float] = Field(
        None,
        description="Minimum size in kilobytes. Set ONLY when the user explicitly says KB/kilobytes. Null otherwise.",
    )
    min_disk_size_mb: Optional[float] = Field(
        None,
        description="Minimum size in megabytes. Set ONLY when the user explicitly says MB/megabytes. Null otherwise.",
    )
    min_disk_size_gb: Optional[float] = Field(
        None,
        description="Minimum size in gigabytes. Set ONLY when the user explicitly says GB/gigabytes. Null otherwise.",
    )
    min_disk_size_tb: Optional[float] = Field(
        None,
        description="Minimum size in terabytes. Set ONLY when the user explicitly says TB/terabytes. Null otherwise.",
    )
    max_disk_size_bytes: Optional[int] = Field(
        None,
        description="Maximum size in raw bytes. Use ONLY if the user specifies bytes explicitly or uses a unit not in {KB, MB, GB, TB}. "
        "If user says 'small' without a number, set to 104857600 (100 MB equivalent). "
        "If user says 'tiny' or 'lightweight', set to 10485760 (10 MB equivalent). Null if not mentioned.",
    )
    max_disk_size_kb: Optional[float] = Field(
        None,
        description="Maximum size in kilobytes. Set ONLY when the user explicitly says KB/kilobytes. Null otherwise.",
    )
    max_disk_size_mb: Optional[float] = Field(
        None,
        description="Maximum size in megabytes. Set ONLY when the user explicitly says MB/megabytes. Null otherwise.",
    )
    max_disk_size_gb: Optional[float] = Field(
        None,
        description="Maximum size in gigabytes. Set ONLY when the user explicitly says GB/gigabytes. Null otherwise.",
    )
    max_disk_size_tb: Optional[float] = Field(
        None,
        description="Maximum size in terabytes. Set ONLY when the user explicitly says TB/terabytes. Null otherwise.",
    )
    min_downloads: Optional[int] = Field(
        None,
        description=(
            "Minimum download count. Set when user says 'above', 'over', 'more than', 'at least' downloads. "
            "If user says 'popular' or 'well-known', use 5000. "
            "If user says 'trending' or 'widely used', use 10000. Null if not mentioned."
        ),
    )
    min_likes: Optional[int] = Field(
        None,
        description=(
            "Minimum like count. Set when user says 'above', 'over', 'more than', 'at least' likes. "
            "If user says 'highly rated' or 'top rated', use 100. "
            "Null if not mentioned."
        ),
    )

class ModelStructuredQuery(BaseModel):
    """Schema for LLM-driven query translation for Models.

    The query translator extracts structured filters from a natural language
    question, enabling pre-filtering before vector search on models.
    Every field is explicitly required in the JSON structure.
    Unmentioned filters MUST be populated with null.
    """

    semantic_query: str = Field(
        ...,
        description="The core semantic search intent, stripped of all filter phrases.",
    )

    # --- Text / categorical filters ---
    task: Optional[str] = Field(
        ...,
        description=(
            "ML task category (e.g., 'text-generation', 'text-classification', 'translation'). "
            "Null if not mentioned."
        ),
    )
    architecture: Optional[str] = Field(
        ...,
        description="Model architecture (e.g., 'llama', 'bert', 'gpt2'). Null if not mentioned.",
    )
    author: Optional[str] = Field(
        ...,
        description="Model author or organisation (e.g., 'meta-llama', 'google', 'microsoft'). Null if not mentioned.",
    )
    library_name: Optional[str] = Field(
        ...,
        description="Library name (e.g., 'transformers', 'peft', 'diffusers'). Null if not mentioned.",
    )
    license: Optional[str] = Field(
        ...,
        description=(
            "License type (e.g., 'apache-2.0', 'mit', 'cc-by-4.0'). "
            "If user says 'open' or 'permissive', use 'mit'. Null if not mentioned."
        ),
    )
    language: Optional[str] = Field(
        ...,
        description="Language the model supports (e.g., 'en', 'Chinese', 'fr'). Null if not mentioned.",
    )
    base_model: Optional[str] = Field(
        ...,
        description=(
            "Base/parent model the model is fine-tuned from "
            "(e.g., 'meta-llama/Llama-2-7b', 'gpt2'). Null if not mentioned."
        ),
    )
    name: Optional[str] = Field(
        ...,
        description=(
            "Model name or partial HuggingFace ID to search for "
            "(e.g., 'distilbert', 'gpt2', 'llama-2'). Null if not mentioned."
        ),
    )
    model_type: Optional[str] = Field(
        ...,
        description=(
            "Model architecture family / type (e.g., 'bert', 't5', 'llama', 'gpt2', 'mistral'). "
            "This is the model_type from config, NOT the full architecture class name. "
            "Null if not mentioned."
        ),
    )
    dataset_name: Optional[str] = Field(
        ...,
        description=(
            "Name of a dataset the model was trained on "
            "(e.g., 'squad', 'imagenet', 'wmt16'). Null if not mentioned."
        ),
    )

    # --- Numeric filters ---
    min_downloads: Optional[int] = Field(
        ...,
        description=(
            "Minimum number of downloads. Set when user says 'above', 'over', 'more than', 'at least' downloads. "
            "Convert words like 'popular' to 10000. Null if not mentioned."
        ),
    )
    min_likes: Optional[int] = Field(
        ...,
        description=(
            "Minimum number of likes. Set when user says 'above', 'over', 'more than', 'at least' likes. "
            "Convert words like 'highly rated' to 500. Null if not mentioned."
        ),
    )

    # --- Disk size filters (per-unit) ---
    min_disk_size_bytes: Optional[int] = Field(
        ...,
        description="Minimum model size in raw bytes. Use ONLY if the user specifies bytes explicitly or uses a unit not in {KB, MB, GB, TB}. Null if not mentioned.",
    )
    min_disk_size_kb: Optional[float] = Field(
        ...,
        description="Minimum model size in kilobytes. Set ONLY when the user explicitly says KB/kilobytes. Null otherwise.",
    )
    min_disk_size_mb: Optional[float] = Field(
        ...,
        description="Minimum model size in megabytes. Set ONLY when the user explicitly says MB/megabytes. Null otherwise.",
    )
    min_disk_size_gb: Optional[float] = Field(
        ...,
        description="Minimum model size in gigabytes. Set ONLY when the user explicitly says GB/gigabytes. Null otherwise.",
    )
    min_disk_size_tb: Optional[float] = Field(
        ...,
        description="Minimum model size in terabytes. Set ONLY when the user explicitly says TB/terabytes. Null otherwise.",
    )
    max_disk_size_bytes: Optional[int] = Field(
        ...,
        description="Maximum model size in raw bytes. Use ONLY if the user specifies bytes explicitly or uses a unit not in {KB, MB, GB, TB}. "
        "If user says 'small' or 'lightweight', set to 2147483648 (2 GB equivalent). Null if not mentioned.",
    )
    max_disk_size_kb: Optional[float] = Field(
        ...,
        description="Maximum model size in kilobytes. Set ONLY when the user explicitly says KB/kilobytes. Null otherwise.",
    )
    max_disk_size_mb: Optional[float] = Field(
        ...,
        description="Maximum model size in megabytes. Set ONLY when the user explicitly says MB/megabytes. Null otherwise.",
    )
    max_disk_size_gb: Optional[float] = Field(
        ...,
        description="Maximum model size in gigabytes. Set ONLY when the user explicitly says GB/gigabytes. Null otherwise.",
    )
    max_disk_size_tb: Optional[float] = Field(
        ...,
        description="Maximum model size in terabytes. Set ONLY when the user explicitly says TB/terabytes. Null otherwise.",
    )

    min_parameters: Optional[int] = Field(
        ...,
        description=(
            "Minimum parameter count. Set when user says 'above', 'over', 'more than', 'at least' parameters. "
            "Convert: '7B'→7000000000, '1B'→1000000000, '70B'→70000000000. "
            "If user says 'large', use 7000000000. Null if not mentioned."
        ),
    )
    max_parameters: Optional[int] = Field(
        ...,
        description=(
            "Maximum parameter count. Set when user says 'below', 'under', 'less than', "
            "'fewer than', 'at most' parameters. "
            "Convert: '1B'→1000000000, '7B'→7000000000. "
            "If user says 'small' or 'lightweight', use 1000000000. Null if not mentioned."
        ),
    )

    # --- Boolean filters ---
    is_gated: Optional[bool] = Field(
        ...,
        description="True for gated/private models. False for open/public. Null if unmentioned.",
    )