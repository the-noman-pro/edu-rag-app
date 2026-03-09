"""FastAPI dependency injection — bridges HTTP layer to workflow engine.

These are FastAPI-specific Depends() wrappers, separate from
workflow/dependencies.py (which handles LangGraph node DI).
"""

from typing import Generator

from sqlalchemy.orm import Session

from infrastructure.database.connection import SessionLocal
from workflow import get_app


def get_graph():
    """Return the compiled LangGraph application.

    Used by route handlers to invoke the pipeline or query flows.
    """
    return get_app()


def get_db_session() -> Generator[Session, None, None]:
    """Yield a transactional database session for direct queries.

    Used by routes that query the database directly (e.g., dataset listing)
    rather than going through the graph.
    """
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
