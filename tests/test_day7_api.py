"""Day 7 production integration tests.

Tests marked with ``real_model`` in their docstring use the actual saved
TF-IDF + Logistic Regression artifact. Tests that monkeypatch inference do so
only to force a deterministic confidence score for review-routing assertions;
their queue and HTTP behavior is real.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.routes.day7 as day7_route
import config
import feedback_log
import model_registry
import retraining
import review_queue
from app.logging_config import configure_logging, log_event
from app.services import model_metadata
from models import pipeline_predict as inference

EXPECTED_CATEGORIES = {"Account", "Billing", "General", "Technical"}


@pytest.fixture
def client() -> TestClient:
    """Run the real FastAPI lifespan for each test."""
    with TestClient(main_module.app) as test_client:
        yield test_client


def _fake_prediction(confidence: float) -> dict[str, object]:
    """Deterministic prediction payload used only for routing tests."""
    remaining = 1.0 - confidence
    other = remaining / 3.0
    return {
        "predicted_category": "Billing",
        "confidence": confidence,
        "class_probabilities": {
            "Account": other,
            "Billing": confidence,
            "General": other,
            "Technical": remaining - (2.0 * other),
        },
        "manual_review": confidence < config.REVIEW_THRESHOLD,
        "review_required": confidence < config.REVIEW_THRESHOLD,
        "top_features": [{"token": "invoice", "importance": 0.5}],
    }


def test_health_endpoint_is_available(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["message"] == "VJ Assist AI API is running"
    assert body["total_tickets"] > 0
    assert response.headers["X-Request-ID"]


def test_model_info_reports_the_real_active_model(client: TestClient) -> None:
    """Real model: real registry registration and metadata inspection."""
    response = client.get("/model-info")

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == model_registry.INITIAL_VERSION_ID
    assert body["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert set(body["classes"]) == EXPECTED_CATEGORIES
    assert body["artifact_exists"] is True
    assert body["artifact_path"] == "models/model.joblib"
    assert body["review_threshold"] == config.REVIEW_THRESHOLD
    assert body["confidence_threshold"] == config.REVIEW_THRESHOLD
    assert body["queue_threshold"] == config.REVIEW_QUEUE_THRESHOLD
    assert body["application_version"] == "0.8.0"
    assert body["total_registered_versions"] >= 1
    assert datetime.fromisoformat(body["updated_at"]).tzinfo is not None


def test_model_info_missing_artifact_returns_503(
    client: TestClient, tmp_path: Path
) -> None:
    missing = tmp_path / "missing-model.joblib"
    model_registry.save_registry(
        {
            "active_version_id": "v1-broken",
            "versions": [
                {
                    "version_id": "v1-broken",
                    "training_time": "2026-12-10T00:00:00+00:00",
                    "dataset_version": "test-dataset",
                    "metrics_summary": {},
                    "artifact_path": str(missing),
                    "active": True,
                }
            ],
        }
    )

    response = client.get("/model-info")

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "Model information is unavailable" in detail
    assert "Traceback" not in detail


def test_batch_prediction_uses_the_real_model(client: TestClient) -> None:
    """Real model: actual inference over a two-ticket batch."""
    payload = {
        "tickets": [
            {
                "ticket_id": "TKT-1001",
                "text": "The invoice total is incorrect and I was charged twice.",
            },
            {
                "text": "I cannot log in after a password reset.",
            },
        ]
    }

    response = client.post("/predict-batch", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert len(body["results"]) == 2
    assert body["review_required_count"] == sum(
        result["review_required"] for result in body["results"]
    )
    assert body["queued_for_review_count"] == sum(
        result["queued_for_review"] for result in body["results"]
    )
    assert body["results"][0]["ticket_id"] == "TKT-1001"
    assert body["results"][1]["ticket_id"] is None
    assert body["results"][0]["index"] == 0
    assert body["results"][1]["index"] == 1

    for result in body["results"]:
        assert result["predicted_category"] in EXPECTED_CATEGORIES
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["manual_review"] is result["review_required"]
        probabilities = result["class_probabilities"]
        assert set(probabilities) == EXPECTED_CATEGORIES
        assert abs(sum(probabilities.values()) - 1.0) < 1e-6
        assert isinstance(result["top_features"], list)

    queue = review_queue.load_queue()
    assert len(queue) == body["queued_for_review_count"]


def test_batch_low_confidence_is_queued_once_and_listed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mocked inference to force low confidence; real queue and API storage."""
    monkeypatch.setattr(
        day7_route,
        "predict_ticket_category_pipeline",
        lambda _: _fake_prediction(0.42),
    )
    payload = {
        "tickets": [
            {
                "ticket_id": "TKT-1002",
                "text": "The invoice total is incorrect.",
            }
        ]
    }

    first = client.post("/predict-batch", json=payload)
    second = client.post("/predict-batch", json=payload)

    assert first.status_code == 200
    assert first.json()["queued_for_review_count"] == 1
    assert first.json()["results"][0]["queued_for_review"] is True
    assert second.status_code == 200
    assert second.json()["results"][0]["queued_for_review"] is True

    queue = client.get("/review-queue?status=pending")
    assert queue.status_code == 200
    records = queue.json()
    assert len(records) == 1
    assert records[0]["ticket_id"] == "TKT-1002"
    assert records[0]["source"] == "low_confidence_prediction"
    assert records[0]["confidence"] == pytest.approx(0.42)


@pytest.mark.parametrize(
    "payload",
    [
        {"tickets": []},
        {"tickets": [{"text": "   "}]},
        {"tickets": [{"ticket_id": "TKT-1"}]},
        {"tickets": [{"ticket_id": "bad id", "text": "A ticket"}]},
        {
            "tickets": [
                {"ticket_id": "TKT-1", "text": "First ticket"},
                {"ticket_id": "TKT-1", "text": "Second ticket"},
            ]
        },
        {
            "tickets": [
                {"text": "Duplicate ticket text"},
                {"text": "  duplicate TICKET text  "},
            ]
        },
    ],
)
def test_batch_validation_rejects_malformed_or_duplicate_input(
    client: TestClient, payload: dict[str, object]
) -> None:
    response = client.post("/predict-batch", json=payload)

    assert response.status_code == 422
    assert "detail" in response.json()


def test_batch_rejects_more_than_configured_limit(client: TestClient) -> None:
    payload = {
        "tickets": [
            {"text": f"Unique ticket number {index}"}
            for index in range(config.MAX_BATCH_SIZE + 1)
        ]
    }

    response = client.post("/predict-batch", json=payload)

    assert response.status_code == 422
    assert "at most" in str(response.json()["detail"]).lower()


def test_batch_missing_model_returns_503(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference, "MODEL_PATH", tmp_path / "missing.joblib")
    inference.clear_pipeline_cache()
    try:
        response = client.post(
            "/predict-batch",
            json={"tickets": [{"text": "The invoice total is incorrect."}]},
        )
    finally:
        inference.clear_pipeline_cache()

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "not available" in detail.lower()
    assert "Traceback" not in detail


def test_batch_inference_failure_does_not_leave_partial_queue(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"count": 0}

    def flaky_prediction(_: str) -> dict[str, object]:
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("private mid-batch failure")
        return _fake_prediction(0.3)

    monkeypatch.setattr(
        day7_route, "predict_ticket_category_pipeline", flaky_prediction
    )

    response = client.post(
        "/predict-batch",
        json={
            "tickets": [
                {"text": "First low-confidence ticket"},
                {"text": "Second low-confidence ticket"},
            ]
        },
    )

    assert response.status_code == 500
    assert "private mid-batch failure" not in json.dumps(response.json())
    assert review_queue.load_queue() == []


def test_feedback_persists_ticket_id_timestamp_and_queue_link(
    client: TestClient,
) -> None:
    ticket_text = "The annual invoice was charged twice."
    response = client.post(
        "/feedback",
        json={
            "ticket_id": "TKT-1001",
            "ticket_text": ticket_text,
            "predicted_label": "technical",
            "confidence": 0.41,
            "corrected_label": "billing",
            "reviewer_notes": "Billing correction.",
        },
    )

    assert response.status_code == 201
    record = response.json()["record"]
    assert record["ticket_id"] == "TKT-1001"
    assert record["predicted_label"] == "Technical"
    assert record["corrected_label"] == "Billing"
    timestamp = datetime.fromisoformat(record["timestamp"])
    assert timestamp.tzinfo is not None

    persisted = [
        json.loads(line)
        for line in feedback_log.FEEDBACK_LOG_PATH.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    assert persisted == [record]

    queue = client.get("/review-queue?status=pending").json()
    assert len(queue) == 1
    assert queue[0]["source"] == "day5_feedback"
    assert queue[0]["suggested_label"] == "Billing"
    assert queue[0]["ticket_id"] == "TKT-1001"


def test_feedback_rejects_invalid_ticket_id(client: TestClient) -> None:
    response = client.post(
        "/feedback",
        json={
            "ticket_id": "bad id with spaces",
            "ticket_text": "A valid ticket text.",
            "predicted_label": "Billing",
            "confidence": 0.5,
        },
    )

    assert response.status_code == 422
    assert not feedback_log.FEEDBACK_LOG_PATH.exists()


def test_retrain_rejects_unsupported_action(client: TestClient) -> None:
    models_dir = retraining.MODELS_DIR

    response = client.post("/retrain", json={"action": "activate"})

    assert response.status_code == 422
    assert "Unsupported retraining action" in str(
        response.json()["detail"]
    )
    assert list(models_dir.glob("ticket_model_*")) == []


def test_retrain_without_approved_feedback_returns_clear_422(
    client: TestClient,
) -> None:
    assert client.get("/model-info").status_code == 200

    response = client.post("/retrain", json={"action": "retrain"})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "No usable approved corrected feedback" in detail
    registry = model_registry.load_registry()
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(registry["versions"]) == 1


def test_retrain_end_to_end_preserves_active_model_and_updates_metadata(
    client: TestClient,
) -> None:
    """Real retraining on the real dataset plus one human-approved record."""
    assert client.get("/model-info").status_code == 200

    flag = client.post(
        "/review-queue/flag",
        json={
            "text": (
                "day seven reviewer approved billing correction for the "
                "annual subscription invoice"
            ),
            "predicted_category": "Technical",
            "confidence": 0.20,
            "corrected_label": "Billing",
            "reviewer": "day7-reviewer",
            "review_comment": "Verified by a human reviewer.",
        },
    )
    assert flag.status_code == 201
    ticket_id = flag.json()["record"]["ticket_id"]
    approve = client.post(
        f"/review-queue/{ticket_id}/approve",
        json={"reviewer": "day7-reviewer", "corrected_label": "Billing"},
    )
    assert approve.status_code == 200

    response = client.post("/retrain", json={"action": "retrain"})

    assert response.status_code == 200
    body = response.json()
    assert body["activated"] is False
    assert body["status"] == "success"
    assert body["new_version_id"].startswith("v2-")
    assert body["active_version_id"] == model_registry.INITIAL_VERSION_ID
    report = body["report"]
    assert report["training_status"] == "success"
    assert report["approved_feedback_samples_used"] == 1
    assert report["active_version_after_retraining"] == (
        model_registry.INITIAL_VERSION_ID
    )
    assert Path(report["report_path"]).is_file()
    assert model_registry.resolve_artifact_path(report["artifact_path"]).is_file()

    registry = model_registry.load_registry()
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    new_version = next(
        version
        for version in registry["versions"]
        if version["version_id"] == body["new_version_id"]
    )
    assert new_version["active"] is False

    assert config.MODEL_METADATA_PATH.is_file()
    metadata = json.loads(
        config.MODEL_METADATA_PATH.read_text(encoding="utf-8")
    )
    assert metadata["model_version"] == model_registry.INITIAL_VERSION_ID
    assert metadata["latest_registered_version_id"] == body["new_version_id"]
    assert metadata["total_registered_versions"] == 2


def test_model_metadata_sync_writes_valid_snapshot(client: TestClient) -> None:
    assert client.get("/model-info").status_code == 200

    metadata = model_metadata.sync_active_model_metadata()

    assert config.MODEL_METADATA_PATH.is_file()
    first_bytes = config.MODEL_METADATA_PATH.read_bytes()
    written = json.loads(first_bytes.decode("utf-8"))
    assert written == metadata
    assert written["model_version"] == model_registry.INITIAL_VERSION_ID
    assert written["artifact_exists"] is True
    assert set(written["classes"]) == EXPECTED_CATEGORIES

    second = model_metadata.sync_active_model_metadata()

    assert second == written
    assert config.MODEL_METADATA_PATH.read_bytes() == first_bytes


def test_structured_logging_writes_json_events(tmp_path: Path) -> None:
    log_path = tmp_path / "app.log"
    try:
        configure_logging(log_path, "INFO", force=True)
        log_event(
            "day7_test_event",
            endpoint="/test",
            request_id="req-123",
            ticket_id="TKT-1001",
            confidence=0.42,
            review_required=True,
        )
        lines = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    finally:
        configure_logging(force=True)

    record = next(item for item in lines if item["event"] == "day7_test_event")
    assert record["level"] == "INFO"
    assert record["endpoint"] == "/test"
    assert record["request_id"] == "req-123"
    assert record["ticket_id"] == "TKT-1001"
    assert record["confidence"] == 0.42
    assert record["review_required"] is True
    assert datetime.fromisoformat(record["timestamp"]).tzinfo is not None


def test_logs_do_not_contain_raw_ticket_text(client: TestClient) -> None:
    configure_logging(force=True)
    unique_text = f"SECRET-TICKET-CONTENT-{uuid.uuid4().hex}"
    unique_note = f"SECRET-REVIEWER-NOTE-{uuid.uuid4().hex}"

    feedback = client.post(
        "/feedback",
        json={
            "ticket_text": unique_text,
            "predicted_label": "Technical",
            "confidence": 0.4,
            "reviewer_notes": unique_note,
        },
    )
    batch = client.post(
        "/predict-batch", json={"tickets": [{"text": unique_text}]}
    )

    assert feedback.status_code == 201
    assert batch.status_code == 200
    log_text = config.LOG_FILE.read_text(encoding="utf-8")
    assert unique_text not in log_text
    assert unique_note not in log_text
    assert "ticket_text" not in log_text
    assert "reviewer_notes" not in log_text


def test_unexpected_error_returns_safe_json_response(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_preview() -> list[object]:
        raise RuntimeError("private-stack-detail")

    monkeypatch.setattr(main_module, "load_preview_records", fail_preview)
    safe_client = TestClient(main_module.app, raise_server_exceptions=False)

    response = safe_client.get("/tickets/preview")

    assert response.status_code == 500
    body = response.json()
    assert "Internal server error" in body["detail"]
    assert body["request_id"]
    assert "private-stack-detail" not in json.dumps(body)
    assert "Traceback" not in json.dumps(body)


def test_openapi_includes_day7_routes(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()

    for path in ("/predict-batch", "/model-info", "/retrain"):
        assert path in spec["paths"]
    schema_names = spec["components"]["schemas"]
    assert "BatchPredictionRequest" in schema_names
    assert "BatchPredictionResponse" in schema_names
    assert "ModelInfoResponse" in schema_names
    assert "RetrainResponse" in schema_names
