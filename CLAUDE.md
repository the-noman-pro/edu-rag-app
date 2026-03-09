# DataLoom — System Context

> **Project name:** `data-loom`
> **Stack:** Python 3.13 · FastAPI · LangGraph · LangChain · Google Gemini · PostgreSQL (pgvector) · SQLAlchemy · Pydantic · pydantic-settings · tenacity · rank-bm25 · PyJWT · Docker · Next.js 16 · TypeScript · shadcn/ui · Tailwind CSS 4

DataLoom is an automated, multi-agent MLOps pipeline designed to map the lineage between Hugging Face datasets and fine-tuned models. The LangGraph-based architecture handles data ingestion, context reduction, LLM-driven structured data extraction, and deep retrieval — exposed via a FastAPI REST API.

---

## 1. Quick Reference — Dev Commands

| Task | Command |
|---|---|
| Install Python deps | `uv sync` |
| Run tests | `uv run pytest` |
| Run API server (dev) | `uv run uvicorn main:app --host 0.0.0.0 --port 8000` |
| Frontend dev server | `cd frontend && npm run dev` |
| Frontend build | `cd frontend && npm run build` |
| Frontend lint | `cd frontend && npm run lint` |
| Docker (all services) | `docker compose up` |
| DB migrations | `uv run python run_migration.py` |

**Pytest config** (`pyproject.toml`): `testpaths = ["tests"]`, `addopts = "-v --tb=short"`.

---

## 2. Project Structure

> Follows Domain-Driven Design (DDD). The `api/` layer is a thin HTTP adapter over the `workflow/` engine.

```text
./
├── api/             # FastAPI HTTP layer (thin adapters over workflow)
│   ├── app.py       # Application factory (CORS, lifespan, router registration)
│   ├── routes/      # Route modules (auth, health, ingest, query, datasets)
│   ├── schemas.py   # API request/response Pydantic models
│   └── dependencies.py  # FastAPI dependency injection (graph, DB session)
├── core/            # Application-level utilities (config via pydantic-settings & centralized logger)
├── domain/          # Pure domain layer (schemas, state definitions, constants)
├── infrastructure/  # External integrations
│   ├── database/    # SQLAlchemy connection, ORM models, repository
│   ├── llm/         # Gemini LLM client & LangChain chains
│   ├── tools/       # HuggingFace Hub client wrapper (with 24h task-category cache)
│   └── vectorstore/ # pgvector stores (dataset + model) & embedding model setup
├── workflow/        # LangGraph state machine & nodes (Agents 1–5)
│   ├── nodes/       # Individual agent node functions
│   ├── graph.py     # Graph construction & compilation
│   ├── edges.py     # Pure routing functions for conditional edges
│   └── dependencies.py  # Dependency container (`get_deps()`)
├── scripts/         # DB init/migration SQL, diagnostic & data-fetching scripts
├── frontend/        # Next.js 16 frontend (standalone App Router)
└── tests/           # Pytest suite with mock fixtures
```

## 3. Global Reliability Standards

- **State management:** Maintained in persistent LangGraph (`MemorySaver`) for resumption.
- **Resilience:** All API/LLM calls implement `tenacity` (retry with backoff). Failed DB writes degrade gracefully.
- **Testing (TDD):** Agents tested via `pytest` and mock fixtures (`tests/fixtures/`). No live API calls in standard testing.
- **Dependency Injection:** External dependencies (LLM, HF client, DB, embeddings, chains) accessed via `get_deps()` container in `workflow/dependencies.py`. API-level DB session injected via `api/dependencies.py`.
- **Pure Nodes:** Each node is a single-responsibility function registered via `StateGraph.add_node()`. Edge functions are pure logic based on state.

---

## 4. Core Data Schemas

### Extraction Schemas (`domain/schemas.py`)

The extraction schemas contain **only** fields that require LLM reading of README text. API-sourced fields (name, license, languages, tasks, disk_size, data_format) are stored in dedicated DB columns populated during ingestion.

**`ExtractedDatasetProfile`** — structured output target for Agent 3:
- `description`, `urls` (`DatasetURLs`), `dataset_structure` (`DatasetStructure` — splits + fields), `statistics` (`Statistics` — token_count, number_of_instances), `creation_and_curation` (`CreationAndCuration` — sources, processing steps, annotation flag), `considerations` (`Considerations` — PII info, biases), `citation`

**`ExtractedModelProfile`** — structured output target for model README extraction in Agent 4:
- `description`, `intended_uses`, `limitations`, `training_parameters`, `evaluation_results`, `license`

**`StructuredQuery`** — NL→filter translation for dataset search (Agent 5). 13 fields:
- `semantic_query`, `task`, `language`, `license`, `author`, `data_format`, `modality`, `size_category`, `gated`, `min_disk_size_bytes`, `max_disk_size_bytes`, `min_downloads`, `min_likes`

**`ModelStructuredQuery`** — NL→filter translation for model search (Agent 5):
- `semantic_query`, `task`, `architecture`, `author`, `library_name`, `name`, `model_type`, `dataset_name`, `license`, `language`, `base_model`, `min_downloads`, `min_likes`, `is_gated`, `min_disk_size_bytes`, `max_disk_size_bytes`, `min_parameters`, `max_parameters`

### Graph State (`domain/state.py`)

Uses `TypedDict` (`PipelineState`) with custom reducers:

| Field | Type | Reducer |
|---|---|---|
| `dataset_ids` | `list[str]` | replacement |
| `limit` | `int` | replacement |
| `raw_cards` | `dict` | `keep_latest` (preserves current if new is empty) |
| `cleaned_cards` | `dict` | `keep_latest` |
| `profiles` | `dict` | `keep_latest` |
| `model_links` | `dict` | `keep_latest` |
| `query` | `str` | `keep_latest` |
| `target` | `str` | `keep_latest` — `"dataset"` or `"model"` |
| `results` | `list` | `keep_latest` |
| `stage` | `str` | `keep_latest` |
| `logs` | `list[str]` | `_add_logs` (append-only accumulator) |

### Constants (`domain/constants.py`)

`NodeName` is a `StrEnum` centralising all LangGraph node identifiers: `INGESTION`, `CONTEXT_REDUCER`, `DATA_EXTRACTOR`, `LINEAGE_FETCHER`, `RETRIEVAL`.

---

## 5. Agent Definitions

### Agent 1: Ingestion & Pagination (`workflow/nodes/ingestion.py`)
Interfaces with the Hugging Face Hub API to fetch datasets. Upserts raw `Dataset` records to Postgres via `repository.py`, populating API-sourced metadata columns (task_categories, license, languages, size_category, data_format, modality, disk_size_bytes).

### Agent 2: Context Reduction (`workflow/nodes/context_reducer.py`)
Sanitizes raw markdown to protect LLMs from noise. Strips HTML, massive tables, and heavy logs, while leaving textual content structurally intact without rigid token truncation.

### Agent 3: Data Extractor (`workflow/nodes/data_extractor.py`)
The intelligence layer. Extracts robust dataset metadata via Gemini's `.with_structured_output(ExtractedDatasetProfile)`. Persists the flattened profile fields as individual columns on the `Dataset` table and generates a 3072-dimensional vector embedding of the description.

### Agent 4: Downstream Lineage (`workflow/nodes/lineage_fetcher.py`)
Queries HF for fine-tuned downstream models, creates `DatasetModelLink` mappings, and enriches `Model` records with full profiles (README extraction via `ExtractedModelProfile`, embedding generation, and metadata persistence).

### Agent 5: Advanced Retrieval Pipeline (`workflow/nodes/retrieval.py`)
A production-grade **dual-target** query agent supporting both dataset and model search. Implements: `Translate` → `Hybrid Search (RRF)` → `Cross-Encoder Re-ranking` → `Map Models`. Combines dense vectors with sparse BM25 matches. The `target` state field (`"dataset"` or `"model"`) determines which vectorstore, query translator, and search function to use.

---

## 6. Database Layer (`infrastructure/database/`)

- **Connection (`connection.py`):** SQLAlchemy engine + `SessionLocal` factory. Provides `get_session()` for direct use and `db()` as a transactional context manager (yield-based with commit/rollback). `init_db()` creates all ORM tables.
- **Models (`models.py`):**
  - `Dataset`: `hf_id`, `name`, `summary`, `homepage_url`, `repository_url`, `paper_url`, `data_splits`, `data_fields`, `token_count`, `number_of_instances`, `source_data`, `processing_steps`, `has_human_annotations`, `personal_and_sensitive_info`, `biases_and_limitations`, `citation`, `downloads`, `likes`, `author`, `pretty_name`, `tags`, `task_categories`, `license`, `languages`, `size_category`, `data_format`, `modality`, `disk_size_bytes` (BigInteger), `created_at`, `gated`, `embedding` (Vector 3072).
  - `Model`: `hf_id`, `name`, `summary`, `intended_uses`, `limitations`, `training_parameters`, `evaluation_results`, `architecture`, `base_model`, `author`, `downloads`, `likes`, `library_name`, `tags`, `pipeline_tag`, `license`, `languages`, `created_at`, `gated`, `embedding` (Vector 3072), `disk_size_bytes` (BigInteger), `parameters` (BigInteger), `model_type` (String — architecture family e.g. "bert", "gpt2"), `datasets` (Text — JSON list of training dataset IDs).
  - `DatasetModelLink`: Many-to-many join table with `UniqueConstraint` on `(dataset_id, model_id)`.
- **Repository (`repository.py`):** Pure data-access layer. Key functions: `upsert_dataset()`, `update_dataset_profile()`, `upsert_model()`, `link_dataset_model()`, `search_datasets_filtered()`, `search_models_filtered()`, `get_models_for_datasets()`.

---

## 7. HTTP API (`api/`) & Frontend (`frontend/`)

**Backend REST API:**
Application factory in `api/app.py` wires CORS middleware, lifespan hooks (`init_db()`), global exception handler, and router registration.

Routes (thin adapters validating pydantic schemas and invoking the `workflow` graph):
- `POST /api/v1/auth/login`: JWT authentication with env-variable credentials.
- `POST /api/v1/auth/verify`: Validate a JWT token.
- `GET  /api/v1/health`: Liveness + database readiness check.
- `POST /api/v1/ingest`: Triggers Agent 1–4 pipeline as a background task. Returns `job_id`.
- `GET  /api/v1/ingest/{job_id}`: Poll job status (with logs and stage progress).
- `POST /api/v1/query`: Triggers synchronous Agent 5 retrieval. Supports `target` field (`"dataset"` or `"model"`).
- `GET  /api/v1/datasets`: Paginated listing with optional task filter.
- `DELETE /api/v1/datasets`: Truncate all datasets, models, and links.

Request/response schemas in `api/schemas.py`. DB session and graph injected via `api/dependencies.py`.

**Next.js 16 Frontend (`frontend/`):**
- Standalone App Router application fully decoupled from the backend.
- Features `shadcn/ui` v4 components (radix-nova style) and an `oklch` dynamic Tailwind CSS 4 theme with dark mode (`next-themes`).
- Pages: login, dashboard home, datasets listing, ingest (job polling), query.
- Auth provider (`providers/auth-provider.tsx`), API client (`lib/api.ts`).
- Env: `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`).

---

## 8. Dependency Container (`workflow/dependencies.py`)

The `Dependencies` dataclass acts as a service locator. Injected services include:
- `llm` — Gemini LLM instance
- `hf_client` — HuggingFace Hub API client
- `vectorstore` — pgvector store for dataset embeddings
- `model_vectorstore` — pgvector store for model embeddings
- `embeddings` — query embedding model
- `db_connection` — transactional DB session generator
- `data_extractor_chain` — structured output chain for datasets (Agent 3)
- `model_extractor_chain` — structured output chain for models (Agent 4)
- `retrieval_chain` — retrieval generation chain (Agent 5)
- `query_translator_chain` — NL→structured query chain (Agent 5)
- `reranker_chain` — cross-encoder re-ranking chain (Agent 5)

Built lazily via `get_deps()` singleton; patchable in tests.

---

## 9. Docker Deployment

Three decoupled services configured in `docker-compose.yml`:
1. **db:** `pgvector/pgvector:pg17` image loading extensions via `scripts/init_db.sql`. Host port `5433` → container port `5432`.
2. **app:** FastAPI multi-stage build (`python:3.13-slim`) running `uv run uvicorn`. Excludes `frontend/`, `.venv/`, `tests/` via `.dockerignore`.
3. **frontend:** Next.js build exposing the standalone dashboard output.

---

## 10. Environment Variables

Required (see `.env.example`):

| Variable | Purpose |
|---|---|
| `GOOGLE_API_KEY` | Gemini LLM access |
| `HUGGINGFACE_TOKEN` | HuggingFace Hub API access |
| `DATABASE_URL` | PostgreSQL connection string (default port `5433` for local Docker) |

Optional / defaults in code:

| Variable | Default | Purpose |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Application log level |
| `ADMIN_USERNAME` | `admin` | API auth credentials |
| `ADMIN_PASSWORD` | `dataloom` | API auth credentials |
| `JWT_SECRET` | `dataloom-secret-change-in-production` | JWT signing key |
| `LANGCHAIN_TRACING_V2` | — | LangSmith tracing toggle |
| `LANGCHAIN_API_KEY` | — | LangSmith API key |
| `LANGCHAIN_PROJECT` | `data-loom` | LangSmith project name |
