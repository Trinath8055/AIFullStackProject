"""Tests for Day 5 feedback validation and append-only local storage."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import feedback_log


@pytest.fixture
def client() -> TestClient:
    with TestClient(main_module.app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def isolated_feedback_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Never touch the real logs/feedback.jsonl during tests."""
    path = tmp_path / "logs" / "feedback.jsonl"
    monkeypatch.setattr(feedback_log, "FEEDBACK_LOG_PATH", path)
    return path


def make_payload(**overrides: object) -> dict[str, object]:
    """Return one valid feedback request payload."""
    payload: dict[str, object] = {
        "ticket_text": "The invoice total is incorrect.",
        "predicted_label": "Billing",
        "confidence": 0.43,
    }
    payload.update(overrides)
    return payload


def read_lines(path: Path) -> list[dict[str, object]]:
    """Parse a JSON Lines file for assertions."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_first_feedback_creates_file_and_record(
    client: TestClient, isolated_feedback_path: Path
) -> None:
    assert not isolated_feedback_path.exists()

    response = client.post(
        "/feedback",
        json=make_payload(predicted_label="billing"),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "success"
    assert body["message"] == "Feedback logged successfully."
    record = body["record"]
    assert set(record) == {
        "ticket_id",
        "ticket_text",
        "predicted_label",
        "confidence",
        "corrected_label",
        "reviewer_notes",
        "timestamp",
    }
    assert record["ticket_id"] is None
    assert record["predicted_label"] == "Billing"
    assert record["corrected_label"] is None
    assert record["reviewer_notes"] is None

    timestamp = datetime.fromisoformat(record["timestamp"])
    assert timestamp.tzinfo is not None
    assert timestamp.utcoffset().total_seconds() == 0

    assert isolated_feedback_path.is_file()
    assert read_lines(isolated_feedback_path) == [record]


def test_second_feedback_appends_without_overwriting(
    client: TestClient, isolated_feedback_path: Path
) -> None:
    first = client.post(
        "/feedback",
        json=make_payload(ticket_text="First ticket", confidence=0.2),
    )
    assert first.status_code == 201
    first_bytes = isolated_feedback_path.read_bytes()

    second = client.post(
        "/feedback",
        json=make_payload(ticket_text="Second ticket", confidence=0.9),
    )

    assert second.status_code == 201
    # The original bytes must still be present at the start of the file.
    assert isolated_feedback_path.read_bytes().startswith(first_bytes)
    records = read_lines(isolated_feedback_path)
    assert len(records) == 2
    assert records[0] == first.json()["record"]
    assert records[1] == second.json()["record"]
    assert records[0]["ticket_text"] == "First ticket"
    assert records[1]["ticket_text"] == "Second ticket"


def test_optional_corrected_label_and_notes_are_stored(
    client: TestClient, isolated_feedback_path: Path
) -> None:
    response = client.post(
        "/feedback",
        json=make_payload(
            corrected_label="technical",
            reviewer_notes="  Needs a technical reviewer.  ",
        ),
    )

    assert response.status_code == 201
    record = response.json()["record"]
    assert record["corrected_label"] == "Technical"
    assert record["reviewer_notes"] == "Needs a technical reviewer."
    assert read_lines(isolated_feedback_path)[0] == record


def test_blank_optional_fields_become_null(
    client: TestClient, isolated_feedback_path: Path
) -> None:
    response = client.post(
        "/feedback",
        json=make_payload(corrected_label="   ", reviewer_notes="   "),
    )

    assert response.status_code == 201
    record = response.json()["record"]
    assert record["corrected_label"] is None
    assert record["reviewer_notes"] is None


def test_storage_treats_blank_corrected_label_as_no_correction(
    isolated_feedback_path: Path,
) -> None:
    record = feedback_log.append_feedback(
        ticket_text="Storage-level ticket",
        predicted_label="Billing",
        confidence=0.5,
        corrected_label="   ",
    )

    assert record["corrected_label"] is None
    assert read_lines(isolated_feedback_path)[0] == record


@pytest.mark.parametrize(
    "confidence",
    [-0.01, 1.01, "nan", "inf", "not-a-number", None, True],
)
def test_invalid_confidence_is_rejected(
    client: TestClient,
    isolated_feedback_path: Path,
    confidence: object,
) -> None:
    response = client.post(
        "/feedback", json=make_payload(confidence=confidence)
    )

    assert response.status_code == 422
    assert not isolated_feedback_path.exists()


@pytest.mark.parametrize(
    "overrides",
    [
        {"predicted_label": "Refunds"},
        {"predicted_label": ""},
        {"corrected_label": "Refunds"},
        {"ticket_text": "   "},
        {"ticket_text": ""},
    ],
)
def test_invalid_labels_and_ticket_text_are_rejected(
    client: TestClient,
    isolated_feedback_path: Path,
    overrides: dict[str, object],
) -> None:
    response = client.post("/feedback", json=make_payload(**overrides))

    assert response.status_code == 422
    assert not isolated_feedback_path.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ticket_text", 123),
        ("predicted_label", 123),
        ("corrected_label", 123),
        ("reviewer_notes", 123),
    ],
)
def test_non_string_fields_are_rejected(
    client: TestClient,
    isolated_feedback_path: Path,
    field: str,
    value: object,
) -> None:
    response = client.post(
        "/feedback", json=make_payload(**{field: value})
    )

    assert response.status_code == 422
    assert not isolated_feedback_path.exists()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"ticket_text": "ticket only"},
        {"ticket_text": "ticket", "predicted_label": "Billing"},
    ],
)
def test_missing_required_fields_are_rejected(
    client: TestClient,
    isolated_feedback_path: Path,
    payload: dict[str, object],
) -> None:
    response = client.post("/feedback", json=payload)

    assert response.status_code == 422
    assert not isolated_feedback_path.exists()


def test_empty_feedback_file_is_handled(isolated_feedback_path: Path) -> None:
    isolated_feedback_path.parent.mkdir(parents=True)
    isolated_feedback_path.touch()

    assert feedback_log.read_feedback_records() == []
    assert feedback_log.read_recent_feedback() == []


def test_recent_feedback_returns_newest_first_and_respects_limit(
    isolated_feedback_path: Path,
) -> None:
    for index in range(3):
        feedback_log.append_feedback(
            ticket_text=f"Ticket {index}",
            predicted_label="Billing",
            confidence=0.5,
        )

    records = feedback_log.read_feedback_records()
    assert [record["ticket_text"] for record in records] == [
        "Ticket 0",
        "Ticket 1",
        "Ticket 2",
    ]

    recent = feedback_log.read_recent_feedback(limit=2)
    assert [record["ticket_text"] for record in recent] == [
        "Ticket 2",
        "Ticket 1",
    ]


@pytest.mark.parametrize("limit", [0, -1, True, "2", 2.5])
def test_invalid_read_limit_is_rejected(
    isolated_feedback_path: Path, limit: object
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        feedback_log.read_feedback_records(limit=limit)  # type: ignore[arg-type]


def test_blank_lines_are_ignored(isolated_feedback_path: Path) -> None:
    isolated_feedback_path.parent.mkdir(parents=True)
    isolated_feedback_path.write_text("\n\n", encoding="utf-8")

    assert feedback_log.read_feedback_records() == []


def test_malformed_feedback_line_is_reported(
    isolated_feedback_path: Path,
) -> None:
    isolated_feedback_path.parent.mkdir(parents=True)
    isolated_feedback_path.write_text("{not valid json\n", encoding="utf-8")

    with pytest.raises(feedback_log.FeedbackStorageError, match="line 1"):
        feedback_log.read_feedback_records()


def test_non_object_feedback_line_is_reported(
    isolated_feedback_path: Path,
) -> None:
    isolated_feedback_path.parent.mkdir(parents=True)
    isolated_feedback_path.write_text('["not", "an", "object"]\n', encoding="utf-8")

    with pytest.raises(feedback_log.FeedbackStorageError, match="JSON object"):
        feedback_log.read_feedback_records()


def test_storage_error_returns_safe_500(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("file blocks directory creation", encoding="utf-8")
    monkeypatch.setattr(
        feedback_log, "FEEDBACK_LOG_PATH", blocker / "feedback.jsonl"
    )

    response = client.post("/feedback", json=make_payload())

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "local storage is unavailable" in detail
    assert "not-a-directory" not in detail
