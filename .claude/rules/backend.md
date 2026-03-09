---
applyTo: "**/*.py"
---

# Python Backend Conventions

## Layer Boundaries (strict, unidirectional)

```
main.py --> api/ --> workflow/ --> infrastructure/
                 \-> domain/   <-- (shared by all)
                      core/    <-- (shared by all)
```

- `workflow/` never imports from `api/`.
- `infrastructure/` only imports from `core/` and `domain/`.
- Nodes never import `settings` directly; use the `deps` container for configured services.

## Node Functions (`workflow/nodes/`)

- Private function taking and returning `dict`: `def _verb(state: dict) -> dict:`
- Export as `RunnableLambda`: `my_node = RunnableLambda(_my_func)`
- **Deferred imports** inside function body to avoid import-time side effects:
  ```python
  def _my_func(state: dict) -> dict:
      from workflow.dependencies import get_deps
      deps = get_deps()
  ```
- Read state via `state.get("key", default)`.
- Return only the keys this node owns, plus `"stage"` and `"logs"`.
- Set `"stage": "<node_name>_complete"`.
- Accumulate human-readable progress into `"logs": [...]`.
- Wrap individual items in `try/except Exception` — log and continue, never abort the whole node.
- Use `tenacity` for retryable external calls (`@retry(stop=stop_after_attempt(3), wait=wait_exponential(...))`).

## Logging

```python
from core.logger import get_logger
logger = get_logger(__name__)
```

`logger.info()` for success, `logger.exception()` for failures, `logger.warning()` for degraded paths.

## Database Access in Nodes

- Import `get_session` and repository functions inside the function body (deferred).
- Manual session lifecycle: `session = get_session()` / `try: ... session.commit()` / `except: session.rollback()` / `finally: session.close()`.
- Repository functions take `session` as the first argument and call `session.flush()`, not `session.commit()`.
- Repository naming: verb-first snake_case (`upsert_dataset`, `search_datasets_filtered`, `link_dataset_model`).

## Chains (`infrastructure/llm/chains.py`)

- String-output: `prompt | llm | StrOutputParser()`
- Structured-output: `prompt | llm.with_structured_output(PydanticModel)`
- Prompts use `ChatPromptTemplate.from_messages([("system", ...), ("human", ...)])`.
- Chains are composed at module level and imported by `Dependencies.from_defaults()`.

## Config

- `from core.config import settings` — only in infrastructure-layer modules.
- Uses `pydantic-settings` (`BaseSettings`) with `load_dotenv()`.

## Edge Functions (`workflow/edges.py`)

- Pure functions: `(state: dict) -> str`. No side effects, no DB, no logging.
- Return `NodeName` enum values.

## Module Docstrings

Every module starts with a triple-quoted docstring: `"""Brief description.\n\nMore detail."""`
