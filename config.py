"""Shared, validated configuration for the VJ Assist AI application.

Configuration is resolved once at import time from three layers, in priority
order:

1. Environment variables (``VJ_*``).
2. A local JSON file, ``config.json`` by default.
3. Safe built-in defaults.

Set ``VJ_CONFIG_PATH`` to load a different JSON file. When that explicit path
is missing or invalid, a :class:`ConfigurationError` is raised with an
actionable message instead of silently falling back to production defaults.

The existing public constants (``REVIEW_THRESHOLD``,
``REVIEW_QUEUE_THRESHOLD``, ``SUPPORTED_LABELS``, and the validation helpers)
are preserved so Day 1-6 modules and tests keep working unchanged.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"
CONFIG_PATH_ENV_VAR = "VJ_CONFIG_PATH"

DEFAULT_REVIEW_THRESHOLD = 0.60
REVIEW_THRESHOLD_ENV_VAR = "VJ_REVIEW_THRESHOLD"
CONFIDENCE_THRESHOLD_ENV_VAR = "VJ_CONFIDENCE_THRESHOLD"

# Day 6 queueing is deliberately separate from the Day 5 review flag.
# A prediction is added to the human review queue below this score.
DEFAULT_QUEUE_THRESHOLD = 0.65
QUEUE_THRESHOLD_ENV_VAR = "VJ_REVIEW_QUEUE_THRESHOLD"

DEFAULT_MODEL_VERSION = "v1-initial"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_MAX_BATCH_SIZE = 100
MAX_BATCH_SIZE_LIMIT = 1000

# The four target labels produced by the Day 3/4 category mapping. Feedback
# validation uses these canonical labels; tests verify the saved model matches.
SUPPORTED_LABELS = frozenset({"Account", "Billing", "General", "Technical"})

_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_MODEL_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,99}$")

_DEFAULTS: dict[str, Any] = {
    "model_artifact_path": "models/model.joblib",
    "review_queue_path": "data/review_queue/review_queue.json",
    "feedback_path": "logs/feedback.jsonl",
    "model_registry_path": "metadata/model_registry.json",
    "model_metadata_path": "artifacts/model_metadata.json",
    "training_data_path": "data/processed_tickets.csv",
    "tickets_data_path": "data/tickets.csv",
    "reports_dir": "reports",
    "log_file": "logs/app.log",
    "confidence_threshold": DEFAULT_REVIEW_THRESHOLD,
    "review_queue_threshold": DEFAULT_QUEUE_THRESHOLD,
    "model_version": DEFAULT_MODEL_VERSION,
    "logging_level": DEFAULT_LOG_LEVEL,
    "max_batch_size": DEFAULT_MAX_BATCH_SIZE,
}


class ConfigurationError(ValueError):
    """Raised when a configuration value is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Validated, resolved application settings."""

    model_artifact_path: Path
    review_queue_path: Path
    feedback_path: Path
    model_registry_path: Path
    model_metadata_path: Path
    training_data_path: Path
    tickets_data_path: Path
    reports_dir: Path
    log_file: Path
    review_threshold: float
    queue_threshold: float
    model_version: str
    log_level: str
    max_batch_size: int
    config_path: Path | None


def validate_review_threshold(value: object) -> float:
    """Return a finite threshold in [0, 1] or raise a clear error."""
    if isinstance(value, bool):
        raise ConfigurationError(
            "REVIEW_THRESHOLD must be a number between 0 and 1."
        )

    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            "REVIEW_THRESHOLD must be a number between 0 and 1, "
            f"found {value!r}."
        ) from exc

    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ConfigurationError(
            f"REVIEW_THRESHOLD must be between 0 and 1, found {threshold!r}."
        )
    return threshold


def validate_queue_threshold(value: object) -> float:
    """Return a finite Day 6 queue threshold in [0, 1]."""
    if isinstance(value, bool):
        raise ConfigurationError(
            "REVIEW_QUEUE_THRESHOLD must be a number between 0 and 1."
        )
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            "REVIEW_QUEUE_THRESHOLD must be a number between 0 and 1, "
            f"found {value!r}."
        ) from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ConfigurationError(
            "REVIEW_QUEUE_THRESHOLD must be between 0 and 1, "
            f"found {threshold!r}."
        )
    return threshold


def validate_model_version(value: object) -> str:
    """Return a non-empty, log-safe model version identifier."""
    if not isinstance(value, str):
        raise ConfigurationError("MODEL_VERSION must be a string.")
    text = value.strip()
    if not _MODEL_VERSION_PATTERN.fullmatch(text):
        raise ConfigurationError(
            "MODEL_VERSION must start with a letter or digit and contain only "
            "letters, digits, '.', '_', ':', or '-'."
        )
    return text


def validate_log_level(value: object) -> str:
    """Return an uppercase standard logging level name."""
    if not isinstance(value, str):
        raise ConfigurationError("LOGGING_LEVEL must be a string.")
    level = value.strip().upper()
    if level not in _LOG_LEVELS:
        raise ConfigurationError(
            "LOGGING_LEVEL must be one of: " + ", ".join(sorted(_LOG_LEVELS))
        )
    return level


def validate_max_batch_size(value: object) -> int:
    """Return a positive batch limit within the supported range."""
    if isinstance(value, bool):
        raise ConfigurationError("MAX_BATCH_SIZE must be an integer.")
    if isinstance(value, float) and not value.is_integer():
        raise ConfigurationError("MAX_BATCH_SIZE must be a whole number.")
    try:
        size = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError("MAX_BATCH_SIZE must be an integer.") from exc
    if not 1 <= size <= MAX_BATCH_SIZE_LIMIT:
        raise ConfigurationError(
            f"MAX_BATCH_SIZE must be between 1 and {MAX_BATCH_SIZE_LIMIT}."
        )
    return size


def _validate_path(value: object, field: str) -> Path:
    """Resolve a configured path relative to the project root."""
    if not isinstance(value, (str, os.PathLike)):
        raise ConfigurationError(f"{field} must be a path string.")
    text = str(value).strip()
    if not text:
        raise ConfigurationError(f"{field} must not be blank.")
    try:
        path = Path(text).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        return path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConfigurationError(
            f"{field} is not a valid path: {value!r}"
        ) from exc


def _read_config_file(path: Path) -> dict[str, Any]:
    """Read and parse one JSON configuration object."""
    if not path.is_file():
        raise ConfigurationError(f"Configuration file not found: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigurationError(
            f"Configuration file could not be read: {path}"
        ) from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"Configuration file is not valid JSON: {path} ({exc.msg})"
        ) from exc
    if not isinstance(data, dict):
        raise ConfigurationError(
            f"Configuration file must contain a JSON object: {path}"
        )
    return data


def _setting(
    data: dict[str, Any],
    key: str,
    aliases: tuple[str, ...] = (),
    env_vars: tuple[str, ...] = (),
    default: Any = None,
) -> Any:
    """Read an environment override, then a JSON key, then a default."""
    for env_var in env_vars:
        raw = os.environ.get(env_var)
        if raw is not None and raw.strip():
            return raw
    for candidate in (key, *aliases):
        if candidate in data:
            return data[candidate]
    return default


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load, validate, and resolve the application configuration.

    A missing default ``config.json`` is valid and uses built-in defaults. A
    missing explicit path (argument or ``VJ_CONFIG_PATH``) is an error so a
    deployment typo cannot silently load different settings.
    """
    explicit = config_path
    if explicit is None:
        env_path = os.environ.get(CONFIG_PATH_ENV_VAR)
        explicit = env_path if env_path and env_path.strip() else None

    resolved_config_path: Path | None
    if explicit is not None:
        candidate = Path(explicit).expanduser()
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        resolved_config_path = candidate.resolve()
        data = _read_config_file(resolved_config_path)
    else:
        resolved_config_path = (
            DEFAULT_CONFIG_PATH.resolve() if DEFAULT_CONFIG_PATH.is_file() else None
        )
        data = (
            _read_config_file(resolved_config_path)
            if resolved_config_path is not None
            else {}
        )

    def value(
        key: str,
        aliases: tuple[str, ...] = (),
        env_vars: tuple[str, ...] = (),
    ) -> Any:
        return _setting(
            data,
            key,
            aliases=aliases,
            env_vars=env_vars,
            default=_DEFAULTS[key],
        )

    review_threshold = validate_review_threshold(
        value(
            "confidence_threshold",
            aliases=("review_threshold",),
            env_vars=(CONFIDENCE_THRESHOLD_ENV_VAR, REVIEW_THRESHOLD_ENV_VAR),
        )
    )
    queue_threshold = validate_queue_threshold(
        value("review_queue_threshold", env_vars=(QUEUE_THRESHOLD_ENV_VAR,))
    )
    model_version = validate_model_version(
        value("model_version", env_vars=("VJ_MODEL_VERSION",))
    )
    log_level = validate_log_level(
        value(
            "logging_level",
            aliases=("log_level",),
            env_vars=("VJ_LOG_LEVEL", "VJ_LOGGING_LEVEL"),
        )
    )
    max_batch_size = validate_max_batch_size(
        value("max_batch_size", env_vars=("VJ_MAX_BATCH_SIZE",))
    )

    path_fields = (
        ("model_artifact_path", ("VJ_MODEL_ARTIFACT_PATH",)),
        ("review_queue_path", ("VJ_REVIEW_QUEUE_PATH",)),
        ("feedback_path", ("VJ_FEEDBACK_PATH",)),
        ("model_registry_path", ("VJ_MODEL_REGISTRY_PATH",)),
        ("model_metadata_path", ("VJ_MODEL_METADATA_PATH",)),
        ("training_data_path", ("VJ_TRAINING_DATA_PATH",)),
        ("tickets_data_path", ("VJ_TICKETS_DATA_PATH",)),
        ("reports_dir", ("VJ_REPORTS_DIR",)),
        ("log_file", ("VJ_LOG_FILE",)),
    )
    paths = {
        field: _validate_path(value(field, env_vars=env_vars), field)
        for field, env_vars in path_fields
    }

    return Settings(
        model_artifact_path=paths["model_artifact_path"],
        review_queue_path=paths["review_queue_path"],
        feedback_path=paths["feedback_path"],
        model_registry_path=paths["model_registry_path"],
        model_metadata_path=paths["model_metadata_path"],
        training_data_path=paths["training_data_path"],
        tickets_data_path=paths["tickets_data_path"],
        reports_dir=paths["reports_dir"],
        log_file=paths["log_file"],
        review_threshold=review_threshold,
        queue_threshold=queue_threshold,
        model_version=model_version,
        log_level=log_level,
        max_batch_size=max_batch_size,
        config_path=resolved_config_path,
    )


# ---------------------------------------------------------------------------
# Module-level settings used by the existing application modules.
# ---------------------------------------------------------------------------

SETTINGS = load_settings()

CONFIG_PATH = SETTINGS.config_path or DEFAULT_CONFIG_PATH
CONFIG_FILE_FOUND = SETTINGS.config_path is not None
CONFIG_SOURCE = "config.json" if CONFIG_FILE_FOUND else "built-in defaults"

MODEL_ARTIFACT_PATH = SETTINGS.model_artifact_path
REVIEW_QUEUE_PATH = SETTINGS.review_queue_path
FEEDBACK_PATH = SETTINGS.feedback_path
MODEL_REGISTRY_PATH = SETTINGS.model_registry_path
MODEL_METADATA_PATH = SETTINGS.model_metadata_path
TRAINING_DATA_PATH = SETTINGS.training_data_path
TICKETS_DATA_PATH = SETTINGS.tickets_data_path
REPORTS_DIR = SETTINGS.reports_dir
LOG_FILE = SETTINGS.log_file
LOG_LEVEL = SETTINGS.log_level
MAX_BATCH_SIZE = SETTINGS.max_batch_size

# Backward-compatible names. They are read at runtime by prediction, queueing,
# and analysis code so monkeypatching or reloading settings remains possible.
REVIEW_THRESHOLD = SETTINGS.review_threshold
REVIEW_QUEUE_THRESHOLD = SETTINGS.queue_threshold
MODEL_VERSION = SETTINGS.model_version


def load_review_threshold() -> float:
    """Read and validate the optional environment override."""
    raw_value = os.environ.get(REVIEW_THRESHOLD_ENV_VAR)
    if raw_value is None or not raw_value.strip():
        raw_value = os.environ.get(CONFIDENCE_THRESHOLD_ENV_VAR)
    if raw_value is not None and raw_value.strip():
        return validate_review_threshold(raw_value)
    current = globals().get("REVIEW_THRESHOLD")
    if current is None:
        current = SETTINGS.review_threshold
    return validate_review_threshold(current)


def load_queue_threshold() -> float:
    """Read and validate the optional Day 6 queue threshold override."""
    raw_value = os.environ.get(QUEUE_THRESHOLD_ENV_VAR)
    if raw_value is not None and raw_value.strip():
        return validate_queue_threshold(raw_value)
    current = globals().get("REVIEW_QUEUE_THRESHOLD")
    if current is None:
        current = SETTINGS.queue_threshold
    return validate_queue_threshold(current)
