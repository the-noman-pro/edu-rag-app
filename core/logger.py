"""Logging setup — configures once, silences noisy third-party loggers."""

import logging
import os

_configured = False

_NOISY_LOGGERS = [
    "urllib3",
    "httpx",
    "httpcore",
    "chromadb",
    "posthog",
    "google_genai",
    "langsmith",
]


def setup_logging() -> None:
    """Configure logging (idempotent — safe to call multiple times)."""
    global _configured
    if _configured:
        return

    log_level = os.getenv("LOG_LEVEL", "INFO")

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Get a named logger, ensuring logging is configured first."""
    setup_logging()
    return logging.getLogger(name)
