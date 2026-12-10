"""Append-only local reviewer feedback storage for Day 5.

Feedback is stored as one JSON object per line in ``logs/feedback.jsonl``.
JSON Lines was chosen because ticket text and reviewer notes may contain
commas, quotes, or newlines. Appending one JSON object per line avoids CSV
header/quoting problems and never rewrites earlier records.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from config import SUPPORTED_LABELS

BASE_DIR = Path(__file__).resolve().parent
FEEDBACK_LOG_PATH = config.FEEDBACK_PATH

MAX_TICKET_TEXT_LENGTH = 5000
MAX_REVIEWER_NOTES_LENGTH = 2000
MAX_TICKET_ID_LENGTH = 100
DEFAULT_RECENT_FEEDBACK_LIMIT = 10

_TICKET_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,99}$")

_CANONICAL_LABELS = {label.lower(): label for label in sorted(SUPPORTED_LABELS)}


class FeedbackStorageError(RuntimeError):
    """Raised when the feedback file cannot be read or written safely."""


class FeedbackValidationError(ValueError):
    """Raised when a feedback field fails validation."""


def canonical_label(value: object) -> str:
    """Return the supported category label with its canonical casing."""
    if not isinstance(value, str):
        raise FeedbackValidationError("Label must be a string.")
    text = value.strip()
    if not text:
        raise FeedbackValidationError("Label must not be blank.")
    canonical = _CANONICAL_LABELS.get(text.lower())
    if canonical is None:
        allowed = ", ".join(sorted(SUPPORTED_LABELS))
        raise FeedbackValidationError(
            f"Unsupported label {value!r}. Expected one of: {allowed}."
        )
    return canonical


def _required_text(value: object, field: str, max_length: int) -> str:
    """Validate and trim a required text field."""
    if not isinstance(value, str):
        raise FeedbackValidationError(f"{field} must be a string.")
    text = value.strip()
    if not text:
        raise FeedbackValidationError(f"{field} must not be blank.")
    if len(text) > max_length:
        raise FeedbackValidationError(
            f"{field} must be at most {max_length} characters."
        )
    return text


def _optional_text(
    value: object, field: str, max_length: int
) -> str | None:
    """Validate and trim an optional text field, treating blanks as None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise FeedbackValidationError(f"{field} must be a string or null.")
    text = value.strip()
    if not text:
        return None
    if len(text) > max_length:
        raise FeedbackValidationError(
            f"{field} must be at most {max_length} characters."
        )
    return text


def _validate_confidence(value: object) -> float:
    """Return a finite confidence in [0, 1]."""
    if isinstance(value, bool):
        raise FeedbackValidationError("confidence must be a number between 0 and 1.")
    try:
        confidence = float(value)
    except (TypeError, ValueError) as exc:
        raise FeedbackValidationError(
            "confidence must be a number between 0 and 1."
        ) from exc
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise FeedbackValidationError(
            "confidence must be between 0 and 1."
        )
    return confidence


def _optional_label(value: object) -> str | None:
    """Treat None or blank as no correction; otherwise validate the label."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return canonical_label(value)


def validate_ticket_id(value: object, field: str = "ticket_id") -> str | None:
    """Validate an optional external ticket identifier.

    Blank values are treated as absent. The accepted form is intentionally
    broad enough for curated IDs (``TKT-1001``) and generated queue IDs
    (``PRED-...``) while rejecting whitespace, path characters, and arbitrary
    free text.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise FeedbackValidationError(f"{field} must be a string or null.")
    text = value.strip()
    if not text:
        return None
    if len(text) > MAX_TICKET_ID_LENGTH or not _TICKET_ID_PATTERN.fullmatch(text):
        raise FeedbackValidationError(
            f"{field} must be 1-{MAX_TICKET_ID_LENGTH} characters and contain "
            "only letters, digits, '.', '_', ':', or '-'."
        )
    return text


def build_feedback_record(
    ticket_text: object,
    predicted_label: object,
    confidence: object,
    corrected_label: object = None,
    reviewer_notes: object = None,
    ticket_id: object = None,
) -> dict[str, Any]:
    """Validate inputs and build one JSON-serializable feedback record."""
    record = {
        "ticket_id": validate_ticket_id(ticket_id),
        "ticket_text": _required_text(
            ticket_text, "ticket_text", MAX_TICKET_TEXT_LENGTH
        ),
        "predicted_label": canonical_label(predicted_label),
        "confidence": _validate_confidence(confidence),
        "corrected_label": _optional_label(corrected_label),
        "reviewer_notes": _optional_text(
            reviewer_notes, "reviewer_notes", MAX_REVIEWER_NOTES_LENGTH
        ),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return record


def append_feedback(
    ticket_text: object,
    predicted_label: object,
    confidence: object,
    corrected_label: object = None,
    reviewer_notes: object = None,
    path: Path | None = None,
    ticket_id: object = None,
) -> dict[str, Any]:
    """Validate and append one record without overwriting earlier records."""
    record = build_feedback_record(
        ticket_text=ticket_text,
        predicted_label=predicted_label,
        confidence=confidence,
        corrected_label=corrected_label,
        reviewer_notes=reviewer_notes,
        ticket_id=ticket_id,
    )

    resolved_path = FEEDBACK_LOG_PATH if path is None else Path(path)
    try:
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        with resolved_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        raise FeedbackStorageError(
            "Feedback could not be saved because local storage is unavailable."
        ) from exc

    return record


def read_feedback_records(
    path: Path | None = None,
    limit: int | None = None,
    newest_first: bool = False,
) -> list[dict[str, Any]]:
    """Read valid feedback records, skipping blank lines.

    A missing or zero-byte file is a valid empty log. Malformed JSON or a
    non-object line raises ``FeedbackStorageError`` so corruption is visible
    rather than silently ignored.
    """
    if limit is not None and (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
    ):
        raise ValueError("limit must be a positive integer or None.")

    resolved_path = FEEDBACK_LOG_PATH if path is None else Path(path)
    if not resolved_path.exists():
        return []
    if not resolved_path.is_file():
        raise FeedbackStorageError("Feedback log path is not a file.")

    try:
        lines = resolved_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise FeedbackStorageError(
            "Feedback log could not be read."
        ) from exc

    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FeedbackStorageError(
                f"Feedback log line {line_number} is not valid JSON."
            ) from exc
        if not isinstance(record, dict):
            raise FeedbackStorageError(
                f"Feedback log line {line_number} is not a JSON object."
            )
        records.append(record)

    if limit is not None:
        records = records[-limit:]
    if newest_first:
        records.reverse()
    return records


def read_recent_feedback(
    limit: int = DEFAULT_RECENT_FEEDBACK_LIMIT,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return the most recent records, newest first, for the dashboard."""
    return read_feedback_records(path=path, limit=limit, newest_first=True)
