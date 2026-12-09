"""FastAPI TestClient coverage for the Day 6 review and model APIs."""

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import config
import feedback_log
import model_registry
import retraining
import review_queue
import train
import train_model


def _write_processed_csv(path: Path, dataframe: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe[["model_text", "category"]].to_csv(path, index=False)
    return path


def _save_pipeline(pipeline, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


@pytest.fixture
def client() -> TestClient:
    with TestClient(main_module.app) as test_client:
        yield test_client


@pytest.fixture
def api_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_dataframe: pd.DataFrame,
) -> SimpleNamespace:
    """Isolate every Day 6 file and register an active v1 model."""
    processed_path = _write_processed_csv(
        tmp_path / "processed.csv", training_dataframe
    )
    raw = train_model.load_processed_data(processed_path)
    prepared = train_model.prepare_training_data(raw)
    split = train_model.split_dataset(prepared.dataframe)
    old_pipeline, _ = train.train_and_evaluate(split.train, split.test)

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    old_model_path = _save_pipeline(
        old_pipeline, models_dir / "model.joblib"
    )
    registry_path = tmp_path / "model_registry.json"
    queue_path = tmp_path / "review_queue.json"
    feedback_path = tmp_path / "feedback.jsonl"

    model_registry.register_version(
        version_id=model_registry.INITIAL_VERSION_ID,
        training_time=datetime.now(timezone.utc).isoformat(),
        dataset_version_value="test-dataset",
        metrics_summary={"accuracy": 0.75},
        artifact_path=old_model_path,
        path=registry_path,
        activate=True,
    )

    monkeypatch.setattr(retraining, "PROCESSED_DATA_PATH", processed_path)
    monkeypatch.setattr(retraining, "QUEUE_PATH", queue_path)
    monkeypatch.setattr(retraining, "REGISTRY_PATH", registry_path)
    monkeypatch.setattr(retraining, "MODELS_DIR", models_dir)
    monkeypatch.setattr(retraining, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(model_registry, "REGISTRY_PATH", registry_path)
    monkeypatch.setattr(review_queue, "QUEUE_PATH", queue_path)
    monkeypatch.setattr(feedback_log, "FEEDBACK_LOG_PATH", feedback_path)
    monkeypatch.setattr(config, "REVIEW_QUEUE_THRESHOLD", 0.65)

    return SimpleNamespace(
        tmp_path=tmp_path,
        processed_path=processed_path,
        queue_path=queue_path,
        registry_path=registry_path,
        models_dir=models_dir,
        reports_dir=reports_dir,
        feedback_path=feedback_path,
        old_model_path=old_model_path,
        old_model_bytes=old_model_path.read_bytes(),
        split=split,
    )


def _flag(
    client: TestClient,
    text: str,
    predicted: str = "General",
    confidence: float = 0.40,
    corrected: str | None = None,
    reviewer: str = "alice",
) -> dict:
    payload = {
        "text": text,
        "predicted_category": predicted,
        "confidence": confidence,
        "reviewer": reviewer,
        "review_comment": "API test flag.",
    }
    if corrected is not None:
        payload["corrected_label"] = corrected
    response = client.post("/review-queue/flag", json=payload)
    assert response.status_code == 201
    return response.json()["record"]


def _approve(
    queue_path: Path,
    text: str,
    predicted: str = "Technical",
    corrected: str = "Billing",
) -> dict:
    record, _ = review_queue.enqueue_user_flag(
        text=text,
        predicted_category=predicted,
        confidence=0.30,
        corrected_label=corrected,
        reviewer="tester",
        path=queue_path,
    )
    return review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="approve",
        reviewer="tester",
        review_comment="Approved in test.",
        path=queue_path,
    )


def _fake_prediction(confidence: float) -> dict[str, object]:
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


def test_low_confidence_prediction_is_automatically_queued(
    client: TestClient,
    api_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main_module,
        "predict_ticket_category_pipeline",
        lambda _: _fake_prediction(0.42),
    )

    response = client.post(
        "/predict/logistic", json={"text": "The invoice total is wrong"}
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "predicted_category",
        "confidence",
        "class_probabilities",
        "manual_review",
        "review_required",
        "top_features",
    }
    records = review_queue.load_queue(api_env.queue_path)
    assert len(records) == 1
    assert records[0]["source"] == "low_confidence_prediction"
    assert records[0]["status"] == "pending"
    assert records[0]["predicted_category"] == "Billing"
    assert records[0]["confidence"] == pytest.approx(0.42)


def test_high_confidence_prediction_is_not_queued(
    client: TestClient,
    api_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main_module,
        "predict_ticket_category_pipeline",
        lambda _: _fake_prediction(0.90),
    )

    response = client.post(
        "/predict/logistic", json={"text": "The invoice total is wrong"}
    )

    assert response.status_code == 200
    assert review_queue.load_queue(api_env.queue_path) == []


def test_flag_endpoint_prevents_duplicates(client: TestClient) -> None:
    first = _flag(
        client,
        "Password reset email never arrives",
        predicted="Technical",
        corrected="Account",
    )
    second_response = client.post(
        "/review-queue/flag",
        json={
            "text": "  password RESET email never arrives ",
            "predicted_category": "Technical",
            "confidence": 0.40,
            "corrected_label": "Account",
            "reviewer": "alice",
        },
    )

    assert second_response.status_code == 201
    second = second_response.json()
    assert second["created"] is False
    assert second["record"]["ticket_id"] == first["ticket_id"]
    assert len(review_queue.load_queue()) == 1


def test_review_queue_listing_and_status_filter(client: TestClient) -> None:
    _flag(client, "First queued ticket")
    _flag(client, "Second queued ticket")

    all_records = client.get("/review-queue")
    pending = client.get("/review-queue?status=pending")
    approved = client.get("/review-queue?status=approved")
    invalid = client.get("/review-queue?status=unknown")

    assert all_records.status_code == 200
    assert len(all_records.json()) == 2
    assert pending.status_code == 200
    assert len(pending.json()) == 2
    assert approved.status_code == 200
    assert approved.json() == []
    assert invalid.status_code == 422


def test_approve_reject_and_defer_endpoints(client: TestClient) -> None:
    approve_record = _flag(client, "Approve this ticket")
    reject_record = _flag(client, "Reject this ticket")
    defer_record = _flag(client, "Defer this ticket")

    approve = client.post(
        f"/review-queue/{approve_record['ticket_id']}/approve",
        json={
            "reviewer": "alice",
            "review_comment": "Corrected to Billing.",
            "corrected_label": "Billing",
        },
    )
    reject = client.post(
        f"/review-queue/{reject_record['ticket_id']}/reject",
        json={"reviewer": "bob", "review_comment": "Duplicate ticket."},
    )
    defer = client.post(
        f"/review-queue/{defer_record['ticket_id']}/defer",
        json={"reviewer": "carol", "review_comment": "Need more detail."},
    )

    assert approve.status_code == 200
    assert approve.json()["record"]["status"] == "approved"
    assert approve.json()["record"]["reviewer"] == "alice"
    assert approve.json()["record"]["reviewed_at"]
    assert approve.json()["record"]["suggested_label"] == "Billing"

    assert reject.status_code == 200
    assert reject.json()["record"]["status"] == "rejected"
    assert reject.json()["record"]["reviewer"] == "bob"

    assert defer.status_code == 200
    assert defer.json()["record"]["status"] == "deferred"
    assert defer.json()["record"]["reviewer"] == "carol"

    invalid_transition = client.post(
        f"/review-queue/{approve_record['ticket_id']}/reject",
        json={"reviewer": "bob"},
    )
    assert invalid_transition.status_code == 409

    missing = client.post(
        "/review-queue/MISSING-1/approve",
        json={"reviewer": "alice"},
    )
    assert missing.status_code == 404


def test_flag_and_action_validation(client: TestClient) -> None:
    invalid_confidence = client.post(
        "/review-queue/flag",
        json={
            "text": "A ticket",
            "predicted_category": "Billing",
            "confidence": 2.0,
        },
    )
    invalid_label = client.post(
        "/review-queue/flag",
        json={
            "text": "A ticket",
            "predicted_category": "NotAClass",
            "confidence": 0.5,
        },
    )
    blank_text = client.post(
        "/review-queue/flag",
        json={
            "text": "   ",
            "predicted_category": "Billing",
            "confidence": 0.5,
        },
    )
    blank_reviewer = client.post(
        "/review-queue/MISSING/approve",
        json={"reviewer": "   "},
    )

    assert invalid_confidence.status_code == 422
    assert invalid_label.status_code == 422
    assert blank_text.status_code == 422
    assert blank_reviewer.status_code == 422


def test_import_feedback_endpoint(client: TestClient, api_env: SimpleNamespace) -> None:
    feedback_log.append_feedback(
        ticket_text="Corrected feedback ticket",
        predicted_label="Technical",
        confidence=0.90,
        corrected_label="Billing",
        path=api_env.feedback_path,
    )
    feedback_log.append_feedback(
        ticket_text="Confident uncorrected feedback",
        predicted_label="General",
        confidence=0.95,
        path=api_env.feedback_path,
    )

    first = client.post("/review-queue/import-feedback")
    second = client.post("/review-queue/import-feedback")

    assert first.status_code == 200
    assert first.json()["imported"] == 1
    assert first.json()["skipped_not_disputed"] == 1
    assert first.json()["total_queue_records"] == 1
    assert second.status_code == 200
    assert second.json()["imported"] == 0
    assert second.json()["skipped_duplicates"] == 1

    records = client.get("/review-queue").json()
    assert len(records) == 1
    assert records[0]["source"] == "day5_feedback"
    assert records[0]["status"] == "pending"


def test_feedback_endpoint_auto_queues_corrected_feedback(
    client: TestClient, api_env: SimpleNamespace
) -> None:
    response = client.post(
        "/feedback",
        json={
            "ticket_text": "Corrected through the feedback endpoint",
            "predicted_label": "Technical",
            "confidence": 0.90,
            "corrected_label": "Billing",
            "reviewer_notes": "Billing issue.",
        },
    )

    assert response.status_code == 201
    records = review_queue.load_queue(api_env.queue_path)
    assert len(records) == 1
    assert records[0]["source"] == "day5_feedback"
    assert records[0]["status"] == "pending"
    assert records[0]["suggested_label"] == "Billing"


def test_feedback_endpoint_does_not_queue_high_confidence_agreement(
    client: TestClient, api_env: SimpleNamespace
) -> None:
    response = client.post(
        "/feedback",
        json={
            "ticket_text": "High confidence agreement",
            "predicted_label": "Billing",
            "confidence": 0.95,
        },
    )

    assert response.status_code == 201
    assert review_queue.load_queue(api_env.queue_path) == []


def test_models_versions_endpoint(client: TestClient) -> None:
    response = client.get("/models/versions")

    assert response.status_code == 200
    body = response.json()
    assert body["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(body["versions"]) == 1
    assert body["versions"][0]["active"] is True
    assert body["versions"][0]["artifact_path"]


def test_retrain_then_activate_endpoint(
    client: TestClient, api_env: SimpleNamespace
) -> None:
    _approve(
        api_env.queue_path,
        "annual plan refund request",
        predicted="Technical",
        corrected="Billing",
    )

    retrain = client.post("/models/retrain")

    assert retrain.status_code == 200
    report = retrain.json()
    assert report["training_status"] == "success"
    assert report["approved_feedback_samples_used"] == 1
    assert report["active_version_after_retraining"] == (
        model_registry.INITIAL_VERSION_ID
    )
    new_version_id = report["new_version_id"]
    assert new_version_id.startswith("v2-")
    assert Path(report["report_path"]).is_file()
    assert model_registry.resolve_artifact_path(report["artifact_path"]).is_file()

    versions = client.get("/models/versions").json()
    assert versions["active_version_id"] == model_registry.INITIAL_VERSION_ID
    new_version = next(
        version
        for version in versions["versions"]
        if version["version_id"] == new_version_id
    )
    assert new_version["active"] is False

    activate = client.post(f"/models/activate/{new_version_id}")

    assert activate.status_code == 200
    assert activate.json()["active_version_id"] == new_version_id
    versions = client.get("/models/versions").json()
    assert versions["active_version_id"] == new_version_id
    assert model_registry.get_active_artifact_path() == (
        model_registry.resolve_artifact_path(report["artifact_path"])
    )


def test_activate_unknown_version_returns_404(client: TestClient) -> None:
    response = client.post("/models/activate/does-not-exist")
    assert response.status_code == 404


def test_activate_invalid_artifact_returns_422(
    client: TestClient, api_env: SimpleNamespace
) -> None:
    registry = model_registry.load_registry(api_env.registry_path)
    registry["versions"].append(
        {
            "version_id": "v2-bad",
            "training_time": datetime.now(timezone.utc).isoformat(),
            "dataset_version": "test-dataset",
            "metrics_summary": {},
            "artifact_path": str(api_env.tmp_path / "missing.joblib"),
            "active": False,
        }
    )
    model_registry.save_registry(registry, api_env.registry_path)

    response = client.post("/models/activate/v2-bad")

    assert response.status_code == 422
    assert client.get("/models/versions").json()["active_version_id"] == (
        model_registry.INITIAL_VERSION_ID
    )


def test_retrain_failure_preserves_active_model(
    client: TestClient,
    api_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _approve(
        api_env.queue_path,
        "approved ticket for the API failure test",
        predicted="Technical",
        corrected="Billing",
    )

    class FailingPipeline:
        def fit(self, *args, **kwargs):
            raise RuntimeError("simulated API training failure")

    monkeypatch.setattr(retraining.train, "build_pipeline", FailingPipeline)

    response = client.post("/models/retrain")

    assert response.status_code == 422
    registry = model_registry.load_registry(api_env.registry_path)
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(registry["versions"]) == 1
    assert api_env.old_model_path.read_bytes() == api_env.old_model_bytes
    assert list(api_env.models_dir.glob("ticket_model_*")) == []


def test_openapi_includes_day6_routes(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    for path in (
        "/review-queue",
        "/review-queue/flag",
        "/review-queue/import-feedback",
        "/review-queue/{ticket_id}/approve",
        "/review-queue/{ticket_id}/reject",
        "/review-queue/{ticket_id}/defer",
        "/models/versions",
        "/models/retrain",
        "/models/activate/{version_id}",
    ):
        assert path in paths
