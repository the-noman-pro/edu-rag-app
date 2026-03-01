# Edu-RAG App

An advanced, locally runnable Educational Retrieval-Augmented Generation (RAG) system built with **LangGraph**, **LangChain**, **Google Gemini**, and **ChromaDB**.

This project demonstrates a production-ready approach to building LLM architectures, featuring a Domain-Driven Design (DDD) folder structure, dynamic routing, semantic caching, and structured outputs.

## 🌟 Key Features

1.  **Multi-Agent Routing (LangGraph)**
    *   **Supervisor Agent**: Analyzes incoming queries and routes them to either an Educational workflow or a Math-solving workflow.
    *   **Education Router**: Determines if a query can be answered using conversational memory or if it requires a Wikipedia retrieval step.
2.  **Symmetric Semantic Caching**
    *   Instead of repeatedly scraping Wikipedia and processing chunks for identical questions, the system embeddings **User Queries** directly into ChromaDB.
    *   When a new question is asked, it performs a fast vector similarity search against past questions (Cosine distance).
    *   If a cache hit occurs (`distance < 0.25`), it instantly retrieves the previously scraped Wikipedia payload, bypassing costly external API calls entirely.
3.  **Secure Math Execution**
    *   A dedicated agent parses mathematical expressions and safely evaluates them locally without polluting the LLM dialogue or risking arbitrary code execution.
4.  **Robust Architecture**
    *   **Pydantic Settings**: Validated environment configuration via `pydantic-settings`.
    *   **Dependency Injection**: All vector stores, LLMs, and prompts are injected centrally, allowing for fast, modular Unit Testing without global import side effects.
    *   **Structured Outputs**: Utilizes Gemini's `.with_structured_output()` to guarantee typesafe parsing for topic and math extraction chains.

---

## 🏗️ Project Structure
This app implements clean Domain-Driven Design principles:

```text
edu-rag-app/
├── core/                   # Application config and centralized logging
├── domain/                 # Graph state definitions and Pydantic schemas
├── infrastructure/         # External integrations (Gemini, Chroma, Wikipedia)
├── workflow/               # LangGraph state machine (Routing, Edges, Nodes)
├── tests/                  # Complete pytest suite
└── main.py                 # Interactive CLI entry point
```

---

## 🚀 Installation

This project uses [uv](https://github.com/astral-sh/uv) purely for lightning-fast dependence resolution and virtual environment management.

### 1. Prerequisites
*   Python 3.10+
*   Install `uv` (if not already installed):
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

### 2. Setup Repository
Clone the repository and sync the dependencies using `uv`:
```bash
git clone <your-repo-url>
cd edu-rag-app

# This automatically creates a .venv and installs everything from uv.lock
uv sync
```

### 3. Environment Variables
Copy the example environment file and insert your API keys:
```bash
cp .env.example .env
```
Ensure you have a valid `GOOGLE_API_KEY` set in your `.env` file to enable Gemini LLM operations and embeddings.

---

## 💻 Usage

To run the interactive Question and Answer loop:

```bash
uv run python main.py
```

### Example Interaction Flow

1.  `"What is quantum computing?"`
    *   *Misses cache -> Retrieves from Wikipedia -> Answers -> Saves Query to ChromaDB*
2.  `"Explain quantum computers to me."`
    *   *Hits ChromaDB cache (Symmetric match) -> Bypasses Wikipedia -> Generates Answer instantly*
3.  `"What is 245 * 13?"`
    *   *Routed to Math Agent -> Safely evaluates expression -> Answers*

---

## 🧪 Testing

The codebase includes comprehensive unit and integration tests powered by `pytest`. Because of the Dependency Injection design, network and LLM calls are safely mocked.

To run the test suite:

```bash
uv run pytest
```

To run tests with detailed output and print statements:
```bash
uv run pytest -v -s
```
