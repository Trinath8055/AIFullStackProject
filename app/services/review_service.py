"""Low-confidence routing used by single and batch prediction endpoints."""

from __future__ import annotations

import logging

import config
import review_queue
from app.logging_config import log_event


def enqueue_low_confidence(
    text: str,
    predicted_category: str,
    confidence: float,
    source: str = "low_confidence_prediction",
    ticket_id: str | None = None,
) -> bool:
    """Queue a low-confidence prediction without hiding the prediction.

    Returns ``True`` when the prediction is represented in the review queue,
    including when an equivalent pending record already existed. Storage
    failures are logged as warnings and never turn a successful prediction
    into an HTTP error.
    """
    try:
        threshold = config.validate_queue_threshold(
            config.REVIEW_QUEUE_THRESHOLD
        )
        if float(confidence) >= threshold:
            return False

        record, created = review_queue.enqueue_prediction(
            text=text,
            predicted_category=predicted_category,
            confidence=float(confidence),
            source=source,
            ticket_id=ticket_id,
        )
        log_event(
            "review_queue_enqueued" if created else "review_queue_duplicate",
            ticket_id=record["ticket_id"],
            predicted_category=record["predicted_category"],
            confidence=round(float(record["confidence"]), 6),
            source=record["source"],
            queue_threshold=threshold,
        )
        return True
    except (review_queue.ReviewQueueError, ValueError, TypeError) as exc:
        log_event(
            "review_queue_enqueue_failed",
            level=logging.WARNING,
            error_type=type(exc).__name__,
            predicted_category=predicted_category,
            confidence=round(float(confidence), 6)
            if isinstance(confidence, (int, float))
            else None,
        )
        return False
