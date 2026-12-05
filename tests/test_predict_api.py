"""Tests for the Day 3 prediction API and regression checks."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from models import predict as inference

EXPECTED_CATEGORIES = {"Account", "Billing", "General", "Technical"}
SAMPLE_TEXTS = [
    "the invoice total is incorrect",
    "the api gateway times out during deployment",
    "i cannot log in after a password reset",
    "how do i change my workspace notification settings",
]


@pytest.fixture
def client() -> TestClient:
    with TestClient(main_module.app) as test_client:
        yield test_client


@pytest.mark.parametrize("text", SAMPLE_TEXTS)
def test_sample_messages_return_valid_predictions(
    client: TestClient,
    trained_artifacts: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
) -> None:
    monkeypatch.setattr(inference, "ARTIFACT_DIR", trained_artifacts)

    response = client.post("/predict", json={"text": text})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "predicted_category",
        "confidence",
        "class_probabilities",
    }
    assert body["predicted_category"] in EXPECTED_CATEGORIES
    assert body["confidence"] is None or 0.0 <= body["confidence"] <= 1.0

    probabilities = body["class_probabilities"]
    assert probabilities is not None
    assert set(probabilities) == EXPECTED_CATEGORIES
    assert all(0.0 <= score <= 1.0 for score in probabilities.values())
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6
    if body["confidence"] is not None:
        assert body["confidence"] == pytest.approx(
            probabilities[body["predicted_category"]]
        )


def test_blank_text_returns_422(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "   "})

    assert response.status_code == 422
    assert "text" in str(response.json()["detail"]).lower()


def test_missing_artifacts_returns_503(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(inference, "ARTIFACT_DIR", tmp_path / "missing")

    response = client.post(
        "/predict", json={"text": "the invoice total is incorrect"}
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "train_model.py" in detail
    assert "not available" in detail.lower()


def test_unexpected_inference_error_returns_500(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_inference(_: str) -> dict[str, object]:
        raise RuntimeError("simulated inference failure")

    monkeypatch.setattr(main_module, "predict_ticket_category", fail_inference)

    response = client.post(
        "/predict", json={"text": "the invoice total is incorrect"}
    )

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "unexpected error" in detail.lower()
    assert "simulated inference failure" not in detail


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": "hello"},
        {"text": None},
        {"text": ""},
    ],
)
def test_malformed_payload_returns_422(
    client: TestClient, payload: dict[str, object]
) -> None:
    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_day2_preview_routes_still_work(client: TestClient) -> None:
    preview = client.get("/tickets/preview")
    alias = client.get("/t/preview")

    assert preview.status_code == 200
    assert alias.status_code == 200
    assert len(preview.json()) == 10
    assert alias.json() == preview.json()


def test_day1_health_route_still_works(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "success"
