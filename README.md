# DataLoom

**Automated multi-agent pipeline mapping HuggingFace dataset-to-model lineage.**

DataLoom is a graph-based MLOps pipeline that automates the process of ingesting HuggingFace datasets, profiling them with LLM-driven classification, and mapping their lineage to downstream fine-tuned models.

---

## Features

- **5-Agent Pipeline** — Ingestion → Context Reduction → Semantic Profiling → Lineage Mapping → Retrieval
- **LangGraph State Machine** — Deterministic graph execution with checkpoint-based resumption
- **Structured Output** — Pydantic-constrained LLM responses prevent hallucination via `StrEnum` fields
- **Hybrid Search** — pgvector semantic search + relational enum filtering
- **Resilience** — `tenacity` exponential backoff on all API calls (HuggingFace, Gemini)
- **Full Test Coverage** — 51 mocked tests, zero live API calls in CI

---

## Architecture

```
Pipeline Mode (Agents 1–4):
START → ingestion → context_reducer → semantic_profiler → lineage_fetcher → END

Query Mode (Agent 5):
START → retrieval → END
```

### Agents

| # | Agent | Module | Role |
|---|-------|--------|------|
| 1 | **Ingestion** | `workflow/nodes/ingestion.py` | Fetch datasets from HuggingFace Hub API |
| 2 | **Context Reducer** | `workflow/nodes/context_reducer.py` | Strip HTML, base64, tables; truncate to token limit |
| 3 | **Semantic Profiler** | `workflow/nodes/semantic_profiler.py` | LLM-driven classification → `DatasetProfile` |
| 4 | **Lineage Fetcher** | `workflow/nodes/lineage_fetcher.py` | Map datasets to downstream models |
| 5 | **Retrieval** | `workflow/nodes/retrieval.py` | Natural language query → vector + relational search |

---

## Project Structure

```
./
├── main.py                           # CLI entry point (ingest / query)
├── pyproject.toml                    # Dependencies (uv)
├── .env / .env.example               # Environment variables
│
├── core/
│   ├── config.py                     # pydantic-settings configuration
│   └── logger.py                     # Centralised logging
│
├── domain/
│   ├── constants.py                  # StrEnums: DomainNiche, TaskSuitability, DataLicense, NodeName
│   ├── schemas.py                    # DatasetProfile Pydantic model
│   └── state.py                      # PipelineState (TypedDict + keep_latest reducer)
│
├── infrastructure/
│   ├── llm/
│   │   ├── client.py                 # ChatGoogleGenerativeAI
│   │   └── chains.py                 # profiler_chain + retrieval_chain
│   ├── tools/
│   │   └── huggingface.py            # HfApi client
│   ├── vectorstore/
│   │   ├── embeddings.py             # GoogleGenerativeAIEmbeddings
│   │   └── pgvector.py              # PGVector store
│   └── database/
│       ├── connection.py             # SQLAlchemy engine + session
│       └── models.py                 # Dataset, Model, DatasetModelLink tables
│
├── workflow/
│   ├── __init__.py                   # Lazy graph builder
│   ├── graph.py                      # StateGraph + conditional edges
│   ├── edges.py                      # Pure routing functions
│   ├── dependencies.py              # DI container (Dependencies dataclass)
│   └── nodes/                        # One file per agent
│
└── tests/
    ├── conftest.py                   # Mock DI + state builders
    ├── fixtures/                     # JSON mock API responses
    ├── test_constants.py
    ├── test_edges.py
    ├── test_state.py
    ├── test_graph_e2e.py
    └── test_nodes/
        ├── test_ingestion.py
        ├── test_context_reducer.py
        ├── test_semantic_profiler.py
        ├── test_lineage_fetcher.py
        └── test_retrieval.py
```

---

## Setup

### Prerequisites

- Python 3.13+
- PostgreSQL with pgvector extension
- Google API key (Gemini)
- HuggingFace token

### Installation

```bash
# Clone and install dependencies
uv sync

# Configure environment
cp .env.example .env
# Edit .env with your API keys and database URL
```

### Database Setup

```sql
CREATE DATABASE dataloom;
\c dataloom
CREATE EXTENSION vector;
```

---

## Usage

```bash
# Start the CLI
uv run python main.py

# Commands:
#   ingest  — Run the full pipeline (fetch → clean → profile → map)
#   query   — Ask a question about datasets
#   quit    — Exit
```

---

## Testing

```bash
# Run full test suite (51 tests, all mocked)
uv run python -m pytest -v

# Run specific agent tests
uv run python -m pytest tests/test_nodes/test_ingestion.py -v
uv run python -m pytest tests/test_graph_e2e.py -v
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Orchestration | LangGraph |
| LLM | Google Gemini (via langchain-google-genai) |
| Vector DB | PostgreSQL + pgvector |
| ORM | SQLAlchemy |
| Schema | Pydantic + pydantic-settings |
| Resilience | tenacity |
| Data Source | HuggingFace Hub API |
| Testing | pytest + pytest-mock |
