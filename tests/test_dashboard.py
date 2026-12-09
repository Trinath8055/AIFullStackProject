"""Tests for the Day 5 HTML error-analysis dashboard and HTML escaping."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import feedback_log
from analysis.validation_analysis import ValidationAnalysisError
from dashboard import render_dashboard


@pytest.fixture
def client() -> TestClient:
    with TestClient(main_module.app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def isolated_feedback_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Keep dashboard tests away from the real feedback log."""
    path = tmp_path / "logs" / "feedback.jsonl"
    monkeypatch.setattr(feedback_log, "FEEDBACK_LOG_PATH", path)
    return path


def make_summary(review_threshold: float = 0.60) -> dict[str, object]:
    """Return a complete analysis summary for dashboard rendering tests."""
    return {
        "total_validation_samples": 2,
        "correct_predictions": 1,
        "incorrect_predictions": 1,
        "overall_accuracy": 0.5,
        "class_wise_accuracy": {
            "Account": {"total": 1, "correct": 1, "accuracy": 1.0},
            "Billing": {"total": 1, "correct": 0, "accuracy": 0.0},
        },
        "common_misclassification_pairs": [
            {"actual": "Billing", "predicted": "Account", "count": 1}
        ],
        "low_confidence_count": 1,
        "low_confidence_examples": [
            {
                "text": "example ticket",
                "actual_label": "Billing",
                "predicted_label": "Account",
                "confidence": 0.4,
                "correct": False,
            }
        ],
        "review_threshold": review_threshold,
        "validation_source": "test held-out split",
        "model": "test_model",
    }


def test_dashboard_returns_html_with_required_sections(
    client: TestClient,
) -> None:
    response = client.get("/dashboard")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    html = response.text

    assert html.startswith("<!doctype html>")
    assert "</html>" in html
    for heading in [
        "VJ Assist AI",
        "Class-wise performance",
        "Common misclassifications",
        "Low-confidence examples",
        "Recent reviewer feedback",
        "Validation samples",
        "Overall accuracy",
        "Review threshold",
    ]:
        assert heading in html

    assert "<table>" in html
    assert "Actual label vs. predicted label" in html
    assert "Most uncertain held-out examples" in html


def test_dashboard_shows_empty_feedback_message(client: TestClient) -> None:
    response = client.get("/dashboard")

    assert response.status_code == 200
    assert "No reviewer feedback has been logged yet" in response.text
    assert "POST /feedback" in response.text


def test_dashboard_displays_newest_feedback_first(
    client: TestClient,
) -> None:
    first = client.post(
        "/feedback",
        json={
            "ticket_text": "First reviewer ticket",
            "predicted_label": "Billing",
            "confidence": 0.4,
        },
    )
    second = client.post(
        "/feedback",
        json={
            "ticket_text": "Second reviewer ticket",
            "predicted_label": "Technical",
            "confidence": 0.3,
            "corrected_label": "Account",
            "reviewer_notes": "Escalate to account team",
        },
    )
    assert first.status_code == 201
    assert second.status_code == 201

    html = client.get("/dashboard").text

    assert "First reviewer ticket" in html
    assert "Second reviewer ticket" in html
    assert "Escalate to account team" in html
    assert html.index("Second reviewer ticket") < html.index("First reviewer ticket")


def test_dashboard_escapes_ticket_text_and_notes(client: TestClient) -> None:
    script_payload = "<script>alert(1)</script>"
    note_payload = "<img src=x onerror=alert(2)>"
    response = client.post(
        "/feedback",
        json={
            "ticket_text": script_payload,
            "predicted_label": "Billing",
            "confidence": 0.2,
            "reviewer_notes": note_payload,
        },
    )
    assert response.status_code == 201

    html = client.get("/dashboard").text

    assert script_payload not in html
    assert note_payload not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;img src=x onerror=alert(2)&gt;" in html


def test_dashboard_handles_unavailable_validation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> dict[str, object]:
        raise ValidationAnalysisError("simulated validation failure")

    monkeypatch.setattr(main_module, "analyze_validation", fail)

    response = client.get("/dashboard")

    assert response.status_code == 200
    assert "Validation results are unavailable" in response.text
    assert "simulated validation failure" in response.text
    assert "Recent reviewer feedback" in response.text
    assert "No reviewer feedback has been logged yet" in response.text


def test_dashboard_displays_analysis_review_threshold(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main_module, "analyze_validation", lambda: make_summary(0.77)
    )

    html = client.get("/dashboard").text

    assert "Review threshold" in html
    assert "77.00%" in html


def test_dashboard_escapes_analysis_error_message(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> dict[str, object]:
        raise ValidationAnalysisError("<script>alert(3)</script>")

    monkeypatch.setattr(main_module, "analyze_validation", fail)

    html = client.get("/dashboard").text

    assert "<script>alert(3)</script>" not in html
    assert "&lt;script&gt;alert(3)&lt;/script&gt;" in html


def test_dashboard_formats_non_finite_metrics_as_na() -> None:
    summary = make_summary()
    summary["overall_accuracy"] = float("nan")
    summary["review_threshold"] = float("inf")
    summary["class_wise_accuracy"]["Billing"]["accuracy"] = float("nan")

    html = render_dashboard(summary, [])

    assert "nan%" not in html.lower()
    assert "inf%" not in html.lower()
    assert html.count("N/A") >= 3
    assert 'class="zero-support"' in html


def test_dashboard_handles_feedback_read_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> list[dict[str, object]]:
        raise feedback_log.FeedbackStorageError(
            "<script>alert(4)</script>"
        )

    monkeypatch.setattr(main_module, "read_recent_feedback", fail)

    response = client.get("/dashboard")

    assert response.status_code == 200
    assert "Feedback could not be displayed" in response.text
    assert "<script>alert(4)</script>" not in response.text
    assert "&lt;script&gt;alert(4)&lt;/script&gt;" in response.text
    assert "Class-wise performance" in response.text
