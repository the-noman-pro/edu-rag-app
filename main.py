"""DataLoom — application entry point.

Creates the FastAPI application instance for uvicorn to serve.

Usage:
    uvicorn main:app --reload          # development
    uvicorn main:app --host 0.0.0.0    # production
"""

from api.app import create_app

app = create_app()
