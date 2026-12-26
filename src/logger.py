import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

DEFAULT_LOG_PATH = "agent.log"
MAX_BYTES = 2 * 1024 * 1024  # 2 MB
BACKUP_COUNT = 3
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    log_path: str | Path | None = None,
    level: int | str | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure root logging with a console handler and a rotating UTF-8 file handler."""
    resolved_path = Path(log_path or os.getenv("LOG_PATH", DEFAULT_LOG_PATH))
    resolved_level = level if level is not None else os.getenv("LOG_LEVEL", "INFO")
    if isinstance(resolved_level, str):
        resolved_level = getattr(logging, resolved_level.upper(), logging.INFO)

    root_logger = logging.getLogger()
    if getattr(root_logger, "_spotify_agent_configured", False) and not force:
        return root_logger

    if force:
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
            handler.close()

    if resolved_path.parent and str(resolved_path.parent) not in ("", "."):
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

    root_logger.setLevel(resolved_level)
    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    # Under pythonw.exe on Windows, sys.stdout and sys.stderr are None.
    if sys.stderr is not None or sys.stdout is not None:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(resolved_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        resolved_path,
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(resolved_level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    root_logger._spotify_agent_configured = True  # type: ignore[attr-defined]

    for noisy in ("urllib3", "httpx", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
