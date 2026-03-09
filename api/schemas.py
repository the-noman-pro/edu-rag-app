"""API request/response schemas — separate from domain/schemas.py.

domain/schemas.py defines LLM structured output contracts (DatasetProfile).
These schemas define HTTP request/response contracts for the REST API.
"""

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    """Request body for POST /api/v1/ingest."""

    dataset_ids: list[str] = Field(
        default_factory=list,
        description="HuggingFace dataset IDs to ingest. Empty list = auto-discover top datasets.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of datasets to auto-discover if dataset_ids is empty.",
    )


class QueryRequest(BaseModel):
    """Request body for POST /api/v1/query."""

    question: str = Field(
        ...,
        min_length=3,
        description="Natural language query about datasets (e.g., 'best coding dataset for causal LM?').",
    )
    target: str = Field(
        default="dataset",
        description="Target entity to search: 'dataset' or 'model'.",
    )


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


class DatasetResult(BaseModel):
    """A single dataset result from a query or listing."""

    hf_id: str
    summary: str = ""
    # --- Flattened profile fields (LLM-extracted) ---
    homepage_url: str | None = None
    repository_url: str | None = None
    paper_url: str | None = None
    data_splits: list[str] = []
    data_fields: list[str] = []
    token_count: str | None = None
    number_of_instances: str | None = None
    source_data: list[str] = []
    processing_steps: list[str] = []
    has_human_annotations: bool | None = None
    personal_and_sensitive_info: str | None = None
    biases_and_limitations: str | None = None
    citation: str | None = None
    # --- API-sourced metadata ---
    task_categories: list[str] = []
    languages: list[str] = []
    license: str | None = None
    downloads: int = 0
    likes: int = 0
    author: str = ""
    pretty_name: str = ""
    tags: list[str] = []
    created_at: str | None = None
    gated: bool = False


class ModelResult(BaseModel):
    """A single model result from a query or listing."""

    hf_id: str
    summary: str = ""
    # --- Flattened profile fields (LLM-extracted) ---
    intended_uses: list[str] = []
    limitations: list[str] = []
    training_parameters: str | None = None
    evaluation_results: str | None = None
    # --- API-sourced metadata ---
    architecture: str = ""
    base_model: str | None = None
    model_type: str = ""
    datasets: list[str] = []
    license: str | None = None
    languages: list[str] = []
    downloads: int = 0
    likes: int = 0
    author: str = ""
    pipeline_tag: str = ""
    tags: str = ""
    created_at: str | None = None
    gated: bool = False
    disk_size_bytes: int | None = None
    parameters: int | None = None


class IngestResponse(BaseModel):
    """Response for POST /api/v1/ingest."""

    job_id: str
    status: str
    message: str


class QueryResponse(BaseModel):
    """Response for POST /api/v1/query."""

    query: str
    target: str
    results: list[DatasetResult | ModelResult]
    count: int


class DatasetListResponse(BaseModel):
    """Response for GET /api/v1/datasets."""

    datasets: list[DatasetResult]
    count: int
    total: int


class HealthResponse(BaseModel):
    """Response for GET /api/v1/health."""

    status: str
    database: str
    version: str
