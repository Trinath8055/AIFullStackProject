"""Structured application logging for VJ Assist AI.

Every event is emitted as one JSON object per line to both the console and a
rotating local log file. The schema intentionally records identifiers,
categories, confidence scores, status codes, and timings, but never raw ticket
text or reviewer free-text content.

The logger is configured once and safely re-used when FastAPI starts multiple
TestClient lifespans.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import config

LOGGER_NAME = "vj_assist"
MAX_FILE_BYTES = 2_000_000
BACKUP_COUNT = 3
MAX_FIELD_STRING = 300

_configured_signature: tuple[str, str] | None = None


def _safe_value(value: object, depth: int = 0) -> object:
    """Convert a structured-log field into a bounded JSON-safe value."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:MAX_FIELD_STRING]
    if depth >= 2:
        return type(value).__name__
    if isinstance(value, (list, tuple)):
        return [_safe_value(item, depth + 1) for item in value[:20]]
    if isinstance(value, dict):
        return {
            str(key)[:80]: _safe_value(item, depth + 1)
            for key, item in list(value.items())[:20]
        }
    return type(value).__name__


class JsonFormatter(logging.Formatter):
    """Render log records as compact JSON Lines."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "event": getattr(record, "event", record.getMessage()),
            "logger": record.name,
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def _mark_handler(handler: logging.Handler) -> logging.Handler:
    setattr(handler, "_vj_assist_handler", True)
    return handler


def configure_logging(
    log_file: Path | None = None,
    level: str | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure the shared logger for console and rotating file output."""
    resolved_file = Path(log_file) if log_file is not None else config.LOG_FILE
    level_name = (level or config.LOG_LEVEL).strip().upper()
    numeric_level = getattr(logging, level_name, logging.INFO)
    signature = (str(resolved_file.resolve()), level_name)

    global _configured_signature
    logger = logging.getLogger(LOGGER_NAME)

    if not force and _configured_signature == signature and logger.handlers:
        return logger

    for handler in list(logger.handlers):
        if getattr(handler, "_vj_assist_handler", False):
            logger.removeHandler(handler)
            handler.close()

    logger.setLevel(numeric_level)
    logger.propagate = False
    formatter = JsonFormatter()

    console_handler = _mark_handler(logging.StreamHandler(stream=sys.stderr))
    console_handler.setFormatter(formatter)
    console_handler.setLevel(numeric_level)
    logger.addHandler(console_handler)

    try:
        resolved_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = _mark_handler(
            RotatingFileHandler(
                resolved_file,
                maxBytes=MAX_FILE_BYTES,
                backupCount=BACKUP_COUNT,
                encoding="utf-8",
            )
        )
    except OSError as exc:
        logger.warning(
            "log_file_unavailable",
            extra={
                "event": "log_file_unavailable",
                "fields": {
                    "path": str(resolved_file),
                    "error_type": type(exc).__name__,
                },
            },
        )
    else:
        file_handler.setFormatter(formatter)
        file_handler.setLevel(numeric_level)
        logger.addHandler(file_handler)

    _configured_signature = signature
    return logger


def log_event(
    event: str,
    *,
    level: int = logging.INFO,
    endpoint: str | None = None,
    request_id: str | None = None,
    exc_info: bool = False,
    **fields: Any,
) -> None:
    """Emit one structured event without exposing sensitive content."""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        configure_logging()

    safe_fields: dict[str, object] = {
        key: _safe_value(value)
        for key, value in fields.items()
        if value is not None
    }
    if endpoint is not None:
        safe_fields["endpoint"] = endpoint
    if request_id is not None:
        safe_fields["request_id"] = request_id

    logger.log(
        level,
        event,
        extra={"event": event, "fields": safe_fields},
        exc_info=exc_info,
    )
