"""FastAPI application — lifespan, CORS, routers, and exception handling.

This is the core FastAPI instance that wires everything together.
Routes are thin adapters — zero business logic lives here.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from core.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — startup and shutdown hooks."""
    # Startup: ensure DB tables exist
    from infrastructure.database.connection import init_db

    logger.info("Initialising database tables…")
    init_db()
    logger.info("Database ready")

    yield

    # Shutdown: cleanup
    logger.info("Shutting down DataLoom")


def create_app() -> FastAPI:
    """Factory function — builds and configures the FastAPI application."""
    app = FastAPI(
        title="DataLoom API",
        description="Automated multi-agent pipeline mapping HuggingFace dataset-to-model lineage.",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS — allow all origins for local dev; restrict in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Global exception handler for unhandled errors
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception(f"Unhandled error on {request.method} {request.url.path}")
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "path": str(request.url.path),
            },
        )

    # Register route modules under /api/v1
    from api.routes import auth, health, ingest, query, datasets

    app.include_router(auth.router, prefix="/api/v1", tags=["Auth"])
    app.include_router(health.router, prefix="/api/v1", tags=["Health"])
    app.include_router(ingest.router, prefix="/api/v1", tags=["Ingestion"])
    app.include_router(query.router, prefix="/api/v1", tags=["Query"])
    app.include_router(datasets.router, prefix="/api/v1", tags=["Datasets"])

    return app
