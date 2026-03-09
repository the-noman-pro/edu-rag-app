---
applyTo: "tests/**"
---

# Testing Conventions

## Framework

pytest with `unittest.mock` (MagicMock, patch). No `unittest.TestCase`. Config: `testpaths = ["tests"]`, `addopts = "-v --tb=short"`.

Run tests: `uv run pytest`

## Dependency Injection Mocking

- `conftest.py` defines `MockDeps` (mirrors `workflow.dependencies.Dependencies` with MagicMock fields).
- **`patch_deps` fixture** — patches `workflow.dependencies.get_deps` so nodes receive mocked services. This is the primary fixture for all node tests.
- Configure mocks on `patch_deps` attributes: `patch_deps.hf_client.hf_hub_download.return_value = ...`

## State Construction

Use builder functions from `conftest.py`:
```python
state = make_pipeline_state(dataset_ids=["org/dataset"])
state = make_query_state(query="best medical dataset?")
```

Pass only the fields relevant to the test. States are plain `dict` objects.

## Node Test Structure

- **File docstring**: Maps to source module: `"""Tests for ingestion node -- workflow/nodes/ingestion.py."""`
- **Import SUT inside test methods** (not at file top) to avoid premature import-time side effects:
  ```python
  def test_something(self, patch_deps):
      from workflow.nodes.ingestion import _ingest
      result = _ingest(state)
  ```
- **Class-based grouping** by scenario: `TestIngestionWithPresetIds`, `TestDataExtractorHappyPath`, etc.
- **Method naming**: `test_<behavior_description>` in snake_case — describe behavior, not implementation.

## Required Assertions

- Every node test asserts `result["stage"]` is set correctly.
- Every node has at least one "handles error gracefully" test (side_effect raises, node doesn't crash, item skipped).
- Verify mock interactions with `assert_called_once_with(...)`, `.call_count`, `assert_not_called()`.

## Private Helpers

Each test file defines module-level `_make_*` or `_load_*` helpers:
- `_make_mock_dataset(ds_dict)` — MagicMock mimicking HF DatasetInfo
- `_make_valid_profile()` — real Pydantic model with defaults
- `_load_fixture(name)` — loads JSON from `tests/fixtures/`
- `_load_text_fixture(name)` — loads text from `tests/fixtures/`

Fixture path resolution: `Path(__file__).parent.parent / "fixtures"`

## Edge Function Tests

Minimal class-based tests. Pass raw dict, assert return equals a `NodeName` enum member.

## Tool Tests (`test_tools/`)

- No `patch_deps` — patch specific external calls at the exact module path: `patch("infrastructure.tools.huggingface.requests.get")`.
- Manually reset module-level caches before/after tests.
- Import SUT inside test method body (same pattern as node tests).

## E2E Graph Tests (`test_graph_e2e.py`)

- Define a custom `mock_all_services` fixture in the test file.
- Import `get_app()` from `workflow`, call `app.invoke(state, config={"configurable": {"thread_id": "..."}})`.
- Use inline `@patch` decorators for complex internal mocking.
- Assert on final state after full graph execution.

## Anti-Patterns to Avoid

- No `@pytest.mark.*` markers are used in this project.
- No top-level imports of the system under test.
- No live API calls — all external services are mocked.
- No `unittest.TestCase` — use plain pytest classes.
