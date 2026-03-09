"""PostgreSQL connection setup — SQLAlchemy engine and session factory."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from core.config import settings

engine = create_engine(settings.database_url, echo=False)
SessionLocal = sessionmaker(bind=engine)


def get_session() -> Session:
    """Create and return a new database session."""
    return SessionLocal()


def init_db() -> None:
    """Create all tables defined in the ORM models."""
    from infrastructure.database.models import Base

    Base.metadata.create_all(bind=engine)


def db():
    """Provide a transactional database session (context manager).

    Usage:
        with db() as session:
            session.query(...)
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
