"""Tests for the Day 6 review queue and reviewer actions."""

from pathlib import Path

import pytest

import feedback_log
import review_queue


@pytest.fixture
def queue_path(tmp_path: Path) -> Path:
    return tmp_path / "review_queue.json"


def test_missing_and_empty_queue_files_are_valid(
    tmp_path: Path, queue_path: Path
) -> None:
    assert review_queue.load_queue(tmp_path / "missing.json") == []

    queue_path.write_text("", encoding="utf-8")
    assert review_queue.load_queue(queue_path) == []


def test_low_confidence_prediction_is_enqueued_with_required_fields(
    queue_path: Path,
) -> None:
    record, created = review_queue.enqueue_prediction(
        text="The invoice total is wrong",
        predicted_category="Billing",
        confidence=0.42,
        path=queue_path,
    )

    assert created is True
    assert record["ticket_id"].startswith("PRED-")
    assert record["text"] == "The invoice total is wrong"
    assert record["predicted_category"] == "Billing"
    assert record["confidence"] == pytest.approx(0.42)
    assert record["source"] == "low_confidence_prediction"
    assert record["suggested_label"] is None
    assert record["status"] == "pending"
    assert record["reviewer"] is None
    assert record["review_comment"] is None
    assert record["reviewed_at"] is None
    assert record["created_at"]

    assert review_queue.load_queue(queue_path) == [record]


def test_duplicate_prediction_is_prevented(queue_path: Path) -> None:
    first, first_created = review_queue.enqueue_prediction(
        text="App crashes on login",
        predicted_category="Technical",
        confidence=0.31,
        path=queue_path,
    )
    second, second_created = review_queue.enqueue_prediction(
        text="  app CRASHES on login  ",
        predicted_category="Technical",
        confidence=0.31,
        path=queue_path,
    )

    assert first_created is True
    assert second_created is False
    assert second["ticket_id"] == first["ticket_id"]
    assert len(review_queue.load_queue(queue_path)) == 1


def test_duplicate_text_with_different_ticket_id_is_prevented(
    queue_path: Path,
) -> None:
    first, _ = review_queue.enqueue_prediction(
        text="Export is stuck",
        predicted_category="Technical",
        confidence=0.20,
        ticket_id="TKT-1001",
        path=queue_path,
    )
    second, created = review_queue.enqueue_prediction(
        text="export is stuck",
        predicted_category="Technical",
        confidence=0.20,
        ticket_id="TKT-2002",
        path=queue_path,
    )

    assert created is False
    assert second["ticket_id"] == first["ticket_id"]
    assert len(review_queue.load_queue(queue_path)) == 1


def test_user_flag_enriches_existing_pending_record(queue_path: Path) -> None:
    first, _ = review_queue.enqueue_prediction(
        text="Password reset email never arrives",
        predicted_category="Technical",
        confidence=0.51,
        path=queue_path,
    )
    flagged, created = review_queue.enqueue_user_flag(
        text="Password reset email never arrives",
        predicted_category="Technical",
        confidence=0.51,
        corrected_label="Account",
        reviewer="alice",
        review_comment="It is an account issue.",
        path=queue_path,
    )

    assert created is False
    assert flagged["ticket_id"] == first["ticket_id"]
    assert flagged["source"] == "user_flag"
    assert flagged["suggested_label"] == "Account"
    assert flagged["reviewer"] == "alice"
    assert flagged["review_comment"] == "It is an account issue."
    assert flagged["status"] == "pending"
    assert len(review_queue.load_queue(queue_path)) == 1


def test_queue_rejects_invalid_values(queue_path: Path) -> None:
    with pytest.raises(review_queue.ReviewQueueValidationError):
        review_queue.enqueue_prediction(
            text="   ",
            predicted_category="Billing",
            confidence=0.5,
            path=queue_path,
        )
    with pytest.raises(review_queue.ReviewQueueValidationError):
        review_queue.enqueue_prediction(
            text="Valid text",
            predicted_category="NotAClass",
            confidence=0.5,
            path=queue_path,
        )
    with pytest.raises(review_queue.ReviewQueueValidationError):
        review_queue.enqueue_prediction(
            text="Valid text",
            predicted_category="Billing",
            confidence=1.5,
            path=queue_path,
        )


def test_approve_records_reviewer_details(queue_path: Path) -> None:
    record, _ = review_queue.enqueue_prediction(
        text="Refund not received",
        predicted_category="Technical",
        confidence=0.40,
        path=queue_path,
    )
    approved = review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="approve",
        reviewer="alice",
        review_comment="Corrected to Billing.",
        corrected_label="Billing",
        path=queue_path,
    )

    assert approved["status"] == "approved"
    assert approved["reviewer"] == "alice"
    assert approved["review_comment"] == "Corrected to Billing."
    assert approved["suggested_label"] == "Billing"
    assert approved["reviewed_at"]
    assert approved["created_at"]


def test_reject_records_reviewer_details(queue_path: Path) -> None:
    record, _ = review_queue.enqueue_prediction(
        text="Unclear request",
        predicted_category="General",
        confidence=0.25,
        path=queue_path,
    )
    rejected = review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="reject",
        reviewer="bob",
        review_comment="Duplicate of another ticket.",
        path=queue_path,
    )

    assert rejected["status"] == "rejected"
    assert rejected["reviewer"] == "bob"
    assert rejected["review_comment"] == "Duplicate of another ticket."
    assert rejected["reviewed_at"]


def test_defer_then_approve_is_allowed(queue_path: Path) -> None:
    record, _ = review_queue.enqueue_prediction(
        text="Need more information",
        predicted_category="General",
        confidence=0.30,
        path=queue_path,
    )
    deferred = review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="defer",
        reviewer="carol",
        review_comment="Waiting for customer reply.",
        path=queue_path,
    )
    assert deferred["status"] == "deferred"

    approved = review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="approve",
        reviewer="carol",
        review_comment="Confirmed after reply.",
        corrected_label="General",
        path=queue_path,
    )
    assert approved["status"] == "approved"


def test_invalid_ticket_id_raises_not_found(queue_path: Path) -> None:
    with pytest.raises(review_queue.ReviewQueueNotFound):
        review_queue.apply_action(
            ticket_id="MISSING-1",
            action="approve",
            reviewer="alice",
            path=queue_path,
        )


def test_invalid_status_transitions_are_blocked(queue_path: Path) -> None:
    record, _ = review_queue.enqueue_prediction(
        text="Ambiguous ticket",
        predicted_category="General",
        confidence=0.20,
        path=queue_path,
    )
    review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="approve",
        reviewer="alice",
        corrected_label="General",
        path=queue_path,
    )

    for action in ("approve", "reject", "defer"):
        with pytest.raises(review_queue.ReviewQueueStateError):
            review_queue.apply_action(
                ticket_id=record["ticket_id"],
                action=action,
                reviewer="bob",
                path=queue_path,
            )


def test_deferred_record_cannot_be_deferred_again(queue_path: Path) -> None:
    record, _ = review_queue.enqueue_prediction(
        text="Deferred once",
        predicted_category="General",
        confidence=0.20,
        path=queue_path,
    )
    review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="defer",
        reviewer="alice",
        path=queue_path,
    )

    with pytest.raises(review_queue.ReviewQueueStateError):
        review_queue.apply_action(
            ticket_id=record["ticket_id"],
            action="defer",
            reviewer="alice",
            path=queue_path,
        )


def test_only_approved_records_with_explicit_label_are_eligible(
    queue_path: Path,
) -> None:
    approved_with_label, _ = review_queue.enqueue_prediction(
        text="Approved with correction",
        predicted_category="Technical",
        confidence=0.30,
        path=queue_path,
    )
    review_queue.apply_action(
        ticket_id=approved_with_label["ticket_id"],
        action="approve",
        reviewer="alice",
        corrected_label="Billing",
        path=queue_path,
    )

    approved_without_label, _ = review_queue.enqueue_prediction(
        text="Approved without correction",
        predicted_category="General",
        confidence=0.30,
        path=queue_path,
    )
    review_queue.apply_action(
        ticket_id=approved_without_label["ticket_id"],
        action="approve",
        reviewer="alice",
        path=queue_path,
    )

    rejected, _ = review_queue.enqueue_prediction(
        text="Rejected with correction",
        predicted_category="Account",
        confidence=0.30,
        path=queue_path,
    )
    review_queue.apply_action(
        ticket_id=rejected["ticket_id"],
        action="reject",
        reviewer="bob",
        corrected_label="Account",
        path=queue_path,
    )

    deferred, _ = review_queue.enqueue_prediction(
        text="Deferred with correction",
        predicted_category="Billing",
        confidence=0.30,
        path=queue_path,
    )
    review_queue.apply_action(
        ticket_id=deferred["ticket_id"],
        action="defer",
        reviewer="carol",
        corrected_label="Billing",
        path=queue_path,
    )

    eligible = review_queue.approved_training_records(queue_path)
    assert [record["ticket_id"] for record in eligible] == [
        approved_with_label["ticket_id"]
    ]
    # The predicted label is never used as a fallback ground-truth label.
    assert eligible[0]["suggested_label"] == "Billing"
    assert eligible[0]["predicted_category"] == "Technical"


def test_feedback_import_is_pending_deduplicated_and_preserved(
    tmp_path: Path, queue_path: Path
) -> None:
    feedback_path = tmp_path / "feedback.jsonl"
    feedback_log.append_feedback(
        ticket_text="Corrected refund ticket",
        predicted_label="Technical",
        confidence=0.90,
        corrected_label="Billing",
        reviewer_notes="Refund issue is billing.",
        path=feedback_path,
    )
    feedback_log.append_feedback(
        ticket_text="Low confidence no correction",
        predicted_label="Account",
        confidence=0.20,
        path=feedback_path,
    )
    feedback_log.append_feedback(
        ticket_text="High confidence no correction",
        predicted_label="General",
        confidence=0.95,
        path=feedback_path,
    )
    feedback_log.append_feedback(
        ticket_text="Explicitly confirmed label",
        predicted_label="Billing",
        confidence=0.90,
        corrected_label="Billing",
        path=feedback_path,
    )
    original_feedback = feedback_path.read_bytes()

    summary = review_queue.import_feedback(
        feedback_path=feedback_path, path=queue_path
    )

    assert summary["imported"] == 3
    assert summary["skipped_not_disputed"] == 1
    assert summary["total_queue_records"] == 3
    assert feedback_path.read_bytes() == original_feedback

    records = review_queue.load_queue(queue_path)
    assert all(record["status"] == "pending" for record in records)
    assert all(record["source"] == "day5_feedback" for record in records)
    assert all(record["reviewed_at"] is None for record in records)
    assert all(record["reviewer"] is None for record in records)

    by_text = {record["text"]: record for record in records}
    assert by_text["Corrected refund ticket"]["predicted_category"] == "Technical"
    assert by_text["Corrected refund ticket"]["suggested_label"] == "Billing"
    assert by_text["Low confidence no correction"]["suggested_label"] is None
    assert by_text["Explicitly confirmed label"]["suggested_label"] == "Billing"
    assert "High confidence no correction" not in by_text

    second = review_queue.import_feedback(
        feedback_path=feedback_path, path=queue_path
    )
    assert second["imported"] == 0
    assert second["skipped_duplicates"] == 3
    assert len(review_queue.load_queue(queue_path)) == 3


def test_feedback_import_handles_missing_log(
    tmp_path: Path, queue_path: Path
) -> None:
    summary = review_queue.import_feedback(
        feedback_path=tmp_path / "missing.jsonl", path=queue_path
    )
    assert summary == {
        "imported": 0,
        "skipped_duplicates": 0,
        "skipped_not_disputed": 0,
        "total_queue_records": 0,
    }


def test_approved_feedback_with_suggested_label_is_eligible(
    tmp_path: Path, queue_path: Path
) -> None:
    feedback_path = tmp_path / "feedback.jsonl"
    feedback_log.append_feedback(
        ticket_text="Feedback with a correction",
        predicted_label="Technical",
        confidence=0.80,
        corrected_label="Account",
        path=feedback_path,
    )
    review_queue.import_feedback(feedback_path=feedback_path, path=queue_path)
    record = review_queue.load_queue(queue_path)[0]

    review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="approve",
        reviewer="alice",
        review_comment="Confirmed correction.",
        path=queue_path,
    )

    eligible = review_queue.approved_training_records(queue_path)
    assert len(eligible) == 1
    assert eligible[0]["suggested_label"] == "Account"


def test_queue_summary_reports_actual_counts(queue_path: Path) -> None:
    first, _ = review_queue.enqueue_prediction(
        text="First",
        predicted_category="Billing",
        confidence=0.30,
        path=queue_path,
    )
    second, _ = review_queue.enqueue_prediction(
        text="Second",
        predicted_category="Technical",
        confidence=0.40,
        path=queue_path,
    )
    review_queue.apply_action(
        ticket_id=first["ticket_id"],
        action="approve",
        reviewer="alice",
        corrected_label="Billing",
        path=queue_path,
    )
    review_queue.apply_action(
        ticket_id=second["ticket_id"],
        action="reject",
        reviewer="bob",
        path=queue_path,
    )

    summary = review_queue.queue_summary(queue_path)
    assert summary["total"] == 2
    assert summary["by_status"]["approved"] == 1
    assert summary["by_status"]["rejected"] == 1
    assert summary["approved_with_corrected_label"] == 1
