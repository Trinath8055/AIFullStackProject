"""Shared configuration for the VJ Assist AI application.

The manual-review threshold is defined in exactly one place so that live
predictions, validation analysis, and the dashboard always use the same rule.

The optional environment variable ``VJ_REVIEW_THRESHOLD`` can override the
default without editing code. It is read once at import time and validated.
"""

from __future__ import annotations

import math
import os

DEFAULT_REVIEW_THRESHOLD = 0.60
REVIEW_THRESHOLD_ENV_VAR = "VJ_REVIEW_THRESHOLD"

# Day 6 queueing is deliberately separate from the Day 5 review flag.
# A prediction is added to the human review queue below this score.
DEFAULT_QUEUE_THRESHOLD = 0.65
QUEUE_THRESHOLD_ENV_VAR = "VJ_REVIEW_QUEUE_THRESHOLD"

# The four target labels produced by the Day 3/4 category mapping. Feedback
# validation uses these canonical labels; tests verify the saved model matches.
SUPPORTED_LABELS = frozenset({"Account", "Billing", "General", "Technical"})


class ConfigurationError(ValueError):
    """Raised when a configuration value is missing or invalid."""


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


def load_review_threshold() -> float:
    """Read and validate the optional environment override."""
    raw_value = os.environ.get(REVIEW_THRESHOLD_ENV_VAR)
    if raw_value is None or not raw_value.strip():
        return DEFAULT_REVIEW_THRESHOLD
    return validate_review_threshold(raw_value)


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


def load_queue_threshold() -> float:
    """Read and validate the optional Day 6 queue threshold override."""
    raw_value = os.environ.get(QUEUE_THRESHOLD_ENV_VAR)
    if raw_value is None or not raw_value.strip():
        return DEFAULT_QUEUE_THRESHOLD
    return validate_queue_threshold(raw_value)


# Single shared setting. Import this module instead of copying the value so a
# test or environment override is picked up by the API and review queue.
REVIEW_THRESHOLD = load_review_threshold()
REVIEW_QUEUE_THRESHOLD = load_queue_threshold()
