"""Local human-in-the-loop review queue for Day 6.

The queue is a small JSON list stored at ``data/review_queue/review_queue.json``
by default. It stores one record per ticket message and never silently replaces
existing review decisions. A record moves through these states:

    pending -> approved
    pending -> rejected
    pending -> deferred
    deferred -> approved
    deferred -> rejected

Approved records are eligible for retraining only when they contain an explicit
``suggested_label`` (a human-supplied corrected label). The queue never copies a
model prediction into that field automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
import feedback_log
from feedback_log import (
    FeedbackStorageError,
    FeedbackValidationError,
    canonical_label,
)
from preprocess import normalize_text

BASE_DIR = Path(__file__).resolve().parent
QUEUE_PATH = config.REVIEW_QUEUE_PATH

ALLOWED_STATUSES = ("pending", "approved", "rejected", "deferred")
ALLOWED_SOURCES = (
    "low_confidence_prediction",
    "user_flag",
    "day5_feedback",
)
ALLOWED_ACTIONS = ("approve", "reject", "defer")

MAX_TEXT_LENGTH = 5000
MAX_REVIEWER_LENGTH = 100
MAX_COMMENT_LENGTH = 2000
MAX_TICKET_ID_LENGTH = 100

_TRANSITIONS = {
    "pending": frozenset({"approve", "reject", "defer"}),
    "deferred": frozenset({"approve", "reject"}),
    "approved": frozenset(),
    "rejected": frozenset(),
}


class ReviewQueueError(RuntimeError):
    """Base class for review queue failures."""


class ReviewQueueValidationError(ReviewQueueError, ValueError):
    """Raised when a queue field or action is invalid."""


class ReviewQueueNotFound(ReviewQueueError, LookupError):
    """Raised when a ticket id is not in the queue."""


class ReviewQueueStateError(ReviewQueueError):
    """Raised when an action is not allowed from the current status."""


def _resolve_path(path: Path | None, default: Path) -> Path:
    return default if path is None else Path(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _required_text(value: object, field: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise ReviewQueueValidationError(f"{field} must be a string.")
    text = value.strip()
    if not text:
        raise ReviewQueueValidationError(f"{field} must not be blank.")
    if len(text) > max_length:
        raise ReviewQueueValidationError(
            f"{field} must be at most {max_length} characters."
        )
    return text


def _optional_text(
    value: object, field: str, max_length: int
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ReviewQueueValidationError(f"{field} must be a string or null.")
    text = value.strip()
    if not text:
        return None
    if len(text) > max_length:
        raise ReviewQueueValidationError(
            f"{field} must be at most {max_length} characters."
        )
    return text


def _label(value: object, field: str) -> str:
    try:
        return canonical_label(value)
    except FeedbackValidationError as exc:
        raise ReviewQueueValidationError(f"{field} is invalid: {exc}") from exc


def _optional_label(value: object, field: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return _label(value, field)


def _confidence(value: object) -> float:
    if isinstance(value, bool):
        raise ReviewQueueValidationError(
            "confidence must be a number between 0 and 1."
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ReviewQueueValidationError(
            "confidence must be a number between 0 and 1."
        ) from exc
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ReviewQueueValidationError("confidence must be between 0 and 1.")
    return number


def _status(value: object) -> str:
    if not isinstance(value, str) or value.strip().lower() not in ALLOWED_STATUSES:
        raise ReviewQueueValidationError(
            "status must be one of: " + ", ".join(ALLOWED_STATUSES) + "."
        )
    return value.strip().lower()


def _source(value: object) -> str:
    if not isinstance(value, str) or value.strip() not in ALLOWED_SOURCES:
        raise ReviewQueueValidationError(
            "source must be one of: " + ", ".join(ALLOWED_SOURCES) + "."
        )
    return value.strip()


def _iso_timestamp(value: object, field: str, allow_none: bool = False) -> str | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ReviewQueueValidationError(
            f"{field} must be a non-empty ISO 8601 string."
        )
    text = value.strip()
    try:
        datetime.fromisoformat(text)
    except ValueError as exc:
        raise ReviewQueueValidationError(
            f"{field} must be a valid ISO 8601 timestamp."
        ) from exc
    return text


def _text_key(text: str) -> str:
    normalized = normalize_text(text)
    return normalized or " ".join(text.casefold().split())


def _ticket_id(prefix: str, text: str) -> str:
    digest = hashlib.sha256(_text_key(text).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest.upper()}"


def _validate_record(record: object, index: int) -> dict[str, Any]:
    """Validate one queue record and return a normalized copy."""
    if not isinstance(record, dict):
        raise ReviewQueueValidationError(
            f"Review queue record {index} must be a JSON object."
        )

    ticket_id = _required_text(
        record.get("ticket_id"), "ticket_id", MAX_TICKET_ID_LENGTH
    )
    text = _required_text(record.get("text"), "text", MAX_TEXT_LENGTH)
    predicted_category = _label(
        record.get("predicted_category"), "predicted_category"
    )
    confidence = _confidence(record.get("confidence"))
    source = _source(record.get("source"))
    suggested_label = _optional_label(
        record.get("suggested_label"), "suggested_label"
    )
    status = _status(record.get("status"))
    reviewer = _optional_text(
        record.get("reviewer"), "reviewer", MAX_REVIEWER_LENGTH
    )
    review_comment = _optional_text(
        record.get("review_comment"), "review_comment", MAX_COMMENT_LENGTH
    )
    created_at = _iso_timestamp(record.get("created_at"), "created_at")
    reviewed_at = _iso_timestamp(
        record.get("reviewed_at"), "reviewed_at", allow_none=True
    )

    if status == "pending":
        if reviewed_at is not None:
            raise ReviewQueueValidationError(
                "A pending review record must not have reviewed_at."
            )
    else:
        if reviewed_at is None:
            raise ReviewQueueValidationError(
                f"A {status} review record must have reviewed_at."
            )
        if reviewer is None:
            raise ReviewQueueValidationError(
                f"A {status} review record must have a reviewer."
            )

    return {
        "ticket_id": ticket_id,
        "text": text,
        "predicted_category": predicted_category,
        "confidence": confidence,
        "source": source,
        "suggested_label": suggested_label,
        "status": status,
        "reviewer": reviewer,
        "review_comment": review_comment,
        "created_at": created_at,
        "reviewed_at": reviewed_at,
    }


def load_queue(path: Path | None = None) -> list[dict[str, Any]]:
    """Load the queue; a missing or empty file is a valid empty queue."""
    resolved = _resolve_path(path, QUEUE_PATH)
    if not resolved.exists():
        return []
    if not resolved.is_file():
        raise ReviewQueueError(f"Review queue path is not a file: {resolved}")

    try:
        raw = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReviewQueueError(
            f"Review queue could not be read: {resolved}"
        ) from exc
    if not raw.strip():
        return []

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReviewQueueError(
            f"Review queue contains invalid JSON: {resolved}"
        ) from exc

    if isinstance(data, dict) and isinstance(data.get("records"), list):
        data = data["records"]
    if not isinstance(data, list):
        raise ReviewQueueError(
            "Review queue must contain a JSON list of records."
        )

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(data):
        validated = _validate_record(record, index)
        if validated["ticket_id"] in seen_ids:
            raise ReviewQueueError(
                f"Duplicate ticket_id in review queue: {validated['ticket_id']}"
            )
        seen_ids.add(validated["ticket_id"])
        records.append(validated)
    return records


def save_queue(records: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Validate and atomically replace the queue file."""
    validated = [_validate_record(record, index) for index, record in enumerate(records)]
    seen_ids: set[str] = set()
    for record in validated:
        if record["ticket_id"] in seen_ids:
            raise ReviewQueueError(
                f"Duplicate ticket_id in review queue: {record['ticket_id']}"
            )
        seen_ids.add(record["ticket_id"])

    resolved = _resolve_path(path, QUEUE_PATH)
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        temporary = resolved.with_name(resolved.name + ".tmp")
        temporary.write_text(
            json.dumps(validated, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, resolved)
    except OSError as exc:
        raise ReviewQueueError(
            f"Review queue could not be saved: {resolved}"
        ) from exc
    return resolved


def _find_by_ticket_id(
    records: list[dict[str, Any]], ticket_id: str
) -> dict[str, Any] | None:
    for record in records:
        if record["ticket_id"] == ticket_id:
            return record
    return None


def _find_by_text(
    records: list[dict[str, Any]], text: str
) -> dict[str, Any] | None:
    key = _text_key(text)
    for record in records:
        if _text_key(record["text"]) == key:
            return record
    return None


def enqueue_prediction(
    text: object,
    predicted_category: object,
    confidence: object,
    source: str = "low_confidence_prediction",
    suggested_label: object = None,
    ticket_id: object = None,
    reviewer: object = None,
    review_comment: object = None,
    path: Path | None = None,
) -> tuple[dict[str, Any], bool]:
    """Add one pending record, or enrich an existing pending record.

    Duplicate prevention is based on the normalized ticket text. The same text
    is never stored twice, even when it comes from a prediction and later from
    a human flag or the Day 5 feedback log.
    """
    clean_text = _required_text(text, "text", MAX_TEXT_LENGTH)
    predicted = _label(predicted_category, "predicted_category")
    score = _confidence(confidence)
    clean_source = _source(source)
    suggested = _optional_label(suggested_label, "suggested_label")
    clean_reviewer = _optional_text(reviewer, "reviewer", MAX_REVIEWER_LENGTH)
    clean_comment = _optional_text(
        review_comment, "review_comment", MAX_COMMENT_LENGTH
    )

    if ticket_id is None:
        prefix = {
            "low_confidence_prediction": "PRED",
            "user_flag": "FLAG",
            "day5_feedback": "FB",
        }[clean_source]
        clean_ticket_id = _ticket_id(prefix, clean_text)
    else:
        clean_ticket_id = _required_text(
            ticket_id, "ticket_id", MAX_TICKET_ID_LENGTH
        )

    records = load_queue(path)
    existing = _find_by_ticket_id(records, clean_ticket_id)
    if existing is None:
        existing = _find_by_text(records, clean_text)

    if existing is not None:
        changed = False
        if existing["status"] == "pending":
            if suggested is not None and existing["suggested_label"] is None:
                existing["suggested_label"] = suggested
                changed = True
            if clean_source == "user_flag" and existing["source"] != "user_flag":
                existing["source"] = "user_flag"
                changed = True
            if clean_reviewer is not None and existing["reviewer"] is None:
                existing["reviewer"] = clean_reviewer
                changed = True
            if clean_comment is not None and existing["review_comment"] is None:
                existing["review_comment"] = clean_comment
                changed = True
        if changed:
            save_queue(records, path)
        return existing, False

    record = {
        "ticket_id": clean_ticket_id,
        "text": clean_text,
        "predicted_category": predicted,
        "confidence": score,
        "source": clean_source,
        "suggested_label": suggested,
        "status": "pending",
        "reviewer": clean_reviewer,
        "review_comment": clean_comment,
        "created_at": _now(),
        "reviewed_at": None,
    }
    records.append(record)
    save_queue(records, path)
    return record, True


def enqueue_user_flag(
    text: object,
    predicted_category: object,
    confidence: object,
    corrected_label: object = None,
    reviewer: object = None,
    review_comment: object = None,
    ticket_id: object = None,
    path: Path | None = None,
) -> tuple[dict[str, Any], bool]:
    """Add a user-flagged misclassification to the queue."""
    return enqueue_prediction(
        text=text,
        predicted_category=predicted_category,
        confidence=confidence,
        source="user_flag",
        suggested_label=corrected_label,
        ticket_id=ticket_id,
        reviewer=reviewer,
        review_comment=review_comment,
        path=path,
    )


def _queue_threshold() -> float:
    return config.validate_queue_threshold(config.REVIEW_QUEUE_THRESHOLD)


def is_disputed_feedback(record: dict[str, Any]) -> bool:
    """Return True for corrected or low-confidence Day 5 feedback."""
    if record.get("corrected_label") is not None:
        return True
    try:
        return _confidence(record.get("confidence")) < _queue_threshold()
    except ReviewQueueValidationError:
        return False


def enqueue_feedback_record(
    record: dict[str, Any],
    path: Path | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Import one Day 5 feedback record if it is disputed or corrected.

    The feedback log itself is never modified and the imported record stays
    ``pending``. A reviewer must approve it before it can affect retraining.
    """
    if not isinstance(record, dict):
        raise ReviewQueueValidationError("Feedback record must be a JSON object.")
    if not is_disputed_feedback(record):
        return None, False

    return enqueue_prediction(
        text=record.get("ticket_text"),
        predicted_category=record.get("predicted_label"),
        confidence=record.get("confidence"),
        source="day5_feedback",
        suggested_label=record.get("corrected_label"),
        ticket_id=record.get("ticket_id"),
        reviewer=None,
        review_comment=record.get("reviewer_notes"),
        path=path,
    )


def import_feedback(
    feedback_path: Path | None = None,
    path: Path | None = None,
) -> dict[str, int]:
    """Import disputed/corrected feedback without approving anything."""
    resolved_feedback = (
        feedback_log.FEEDBACK_LOG_PATH
        if feedback_path is None
        else Path(feedback_path)
    )
    try:
        feedback_records = feedback_log.read_feedback_records(path=resolved_feedback)
    except FeedbackStorageError:
        raise

    imported = 0
    skipped_duplicates = 0
    skipped_not_disputed = 0
    for record in feedback_records:
        queued, created = enqueue_feedback_record(record, path=path)
        if queued is None:
            skipped_not_disputed += 1
        elif created:
            imported += 1
        else:
            skipped_duplicates += 1

    total = len(load_queue(path))
    return {
        "imported": imported,
        "skipped_duplicates": skipped_duplicates,
        "skipped_not_disputed": skipped_not_disputed,
        "total_queue_records": total,
    }


def apply_action(
    ticket_id: object,
    action: object,
    reviewer: object,
    review_comment: object = None,
    corrected_label: object = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Approve, reject, or defer one queue record with transition checks."""
    clean_ticket_id = _required_text(
        ticket_id, "ticket_id", MAX_TICKET_ID_LENGTH
    )
    if not isinstance(action, str) or action.strip().lower() not in ALLOWED_ACTIONS:
        raise ReviewQueueValidationError(
            "action must be one of: " + ", ".join(ALLOWED_ACTIONS) + "."
        )
    clean_action = action.strip().lower()
    clean_reviewer = _required_text(
        reviewer, "reviewer", MAX_REVIEWER_LENGTH
    )
    clean_comment = _optional_text(
        review_comment, "review_comment", MAX_COMMENT_LENGTH
    )
    clean_label = _optional_label(corrected_label, "corrected_label")

    records = load_queue(path)
    record = _find_by_ticket_id(records, clean_ticket_id)
    if record is None:
        raise ReviewQueueNotFound(
            f"Review queue ticket not found: {clean_ticket_id}"
        )

    current_status = record["status"]
    if clean_action not in _TRANSITIONS[current_status]:
        raise ReviewQueueStateError(
            f"Cannot {clean_action} a review record with status "
            f"{current_status!r}."
        )

    record["status"] = {
        "approve": "approved",
        "reject": "rejected",
        "defer": "deferred",
    }[clean_action]
    record["reviewer"] = clean_reviewer
    record["review_comment"] = clean_comment
    record["reviewed_at"] = _now()
    if clean_label is not None:
        record["suggested_label"] = clean_label

    save_queue(records, path)
    return record


def approved_training_records(path: Path | None = None) -> list[dict[str, Any]]:
    """Return approved records that contain an explicit human label.

    A record approved without a ``suggested_label`` is deliberately excluded.
    The model's ``predicted_category`` is never used as a fallback label.
    """
    records = load_queue(path)
    eligible: list[dict[str, Any]] = []
    for record in records:
        if record["status"] != "approved":
            continue
        if record.get("suggested_label") is None:
            continue
        if not record.get("text", "").strip():
            continue
        if not record.get("reviewer"):
            continue
        eligible.append(record)
    return eligible


def queue_summary(path: Path | None = None) -> dict[str, Any]:
    """Return actual queue counts for reports and the CLI."""
    records = load_queue(path)
    by_status = {status: 0 for status in ALLOWED_STATUSES}
    by_source = {source: 0 for source in ALLOWED_SOURCES}
    for record in records:
        by_status[record["status"]] += 1
        by_source[record["source"]] += 1
    return {
        "total": len(records),
        "by_status": by_status,
        "by_source": by_source,
        "approved_with_corrected_label": len(approved_training_records(path)),
    }


def main() -> None:
    """Small CLI for inspecting or importing the local queue."""
    parser = argparse.ArgumentParser(description="Inspect the Day 6 review queue.")
    parser.add_argument("--path", type=Path, default=None)
    parser.add_argument("--feedback-path", type=Path, default=None)
    parser.add_argument(
        "--import-feedback",
        action="store_true",
        help="Import disputed/corrected Day 5 feedback into the queue.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print queue counts instead of every record.",
    )
    args = parser.parse_args()

    if args.import_feedback:
        print(
            json.dumps(
                import_feedback(
                    feedback_path=args.feedback_path,
                    path=args.path,
                ),
                indent=2,
            )
        )
        return

    if args.summary:
        print(json.dumps(queue_summary(args.path), indent=2))
        return

    print(json.dumps(load_queue(args.path), indent=2))


if __name__ == "__main__":
    main()
