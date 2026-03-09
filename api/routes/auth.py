"""Authentication routes — JWT-based login with env-variable credentials.

No user database needed. Admin credentials are set via environment variables.
This keeps auth self-contained while following the JWT pattern.
"""

import os
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()

# Auth configuration from environment
_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
_PASSWORD = os.getenv("ADMIN_PASSWORD", "dataloom")
_SECRET = os.getenv("JWT_SECRET", "dataloom-secret-change-in-production")
_ALGORITHM = "HS256"
_TOKEN_EXPIRE_HOURS = 24


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class VerifyResponse(BaseModel):
    valid: bool
    username: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_token(username: str) -> tuple[str, int]:
    """Create a JWT token with expiration."""
    expires_in = _TOKEN_EXPIRE_HOURS * 3600
    payload = {
        "sub": username,
        "exp": datetime.now(timezone.utc) + timedelta(hours=_TOKEN_EXPIRE_HOURS),
        "iat": datetime.now(timezone.utc),
    }
    token = jwt.encode(payload, _SECRET, algorithm=_ALGORITHM)
    return token, expires_in


def _decode_token(token: str) -> dict | None:
    """Decode and validate a JWT token. Returns payload or None."""
    try:
        return jwt.decode(token, _SECRET, algorithms=[_ALGORITHM])
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post(
    "/auth/login",
    response_model=LoginResponse,
    summary="Login",
    description="Authenticate with username and password. Returns a JWT token.",
)
def login(request: LoginRequest) -> LoginResponse:
    """Validate credentials and return a JWT token."""
    if request.username != _USERNAME or request.password != _PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token, expires_in = _create_token(request.username)
    logger.info(f"User '{request.username}' logged in")

    return LoginResponse(access_token=token, expires_in=expires_in)


@router.post(
    "/auth/verify",
    response_model=VerifyResponse,
    summary="Verify token",
    description="Check if a JWT token is valid.",
)
def verify_token(token: str = "") -> VerifyResponse:
    """Validate a JWT token and return its status."""
    if not token:
        return VerifyResponse(valid=False)

    payload = _decode_token(token)
    if payload is None:
        return VerifyResponse(valid=False)

    return VerifyResponse(valid=True, username=payload.get("sub"))
