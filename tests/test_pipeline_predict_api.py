"""Tests for the Day 4 Logistic Regression prediction API."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import train as day4_training
import train_model as day3_training
from models import pipeline_predict as inference
from models import predict as day3_inference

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


@pytest.fixture
def trained_pipeline_path(
    training_dataframe,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Train a small Day 4 pipeline and point inference at the temp file."""
    prepared = day3_training.prepare_training_data(training_dataframe)
    split = day3_training.split_dataset(prepared.dataframe)
    pipeline, _ = day4_training.train_and_evaluate(split.train, split.test)

    model_path = tmp_path / "model.joblib"
    day4_training.save_pipeline(pipeline, model_path)

    monkeypatch.setattr(inference, "MODEL_PATH", model_path)
    inference.clear_pipeline_cache()
    yield model_path
    inference.clear_pipeline_cache()


@pytest.mark.parametrize("text", SAMPLE_TEXTS)
def test_logistic_endpoint_returns_valid_predictions(
    client: TestClient,
    trained_pipeline_path: Path,
    text: str,
) -> None:
    response = client.post("/predict/logistic", json={"text": text})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "predicted_category",
        "confidence",
        "class_probabilities",
    }
    assert body["predicted_category"] in EXPECTED_CATEGORIES
    assert 0.0 <= body["confidence"] <= 1.0

    probabilities = body["class_probabilities"]
    assert set(probabilities) == EXPECTED_CATEGORIES
    assert all(0.0 <= score <= 1.0 for score in probabilities.values())
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6
    assert body["confidence"] == pytest.approx(
        probabilities[body["predicted_category"]]
    )


def test_blank_text_returns_422(
    client: TestClient, trained_pipeline_path: Path
) -> None:
    response = client.post("/predict/logistic", json={"text": "   "})

    assert response.status_code == 422
    assert "text" in str(response.json()["detail"]).lower()


def test_punctuation_only_text_returns_422(
    client: TestClient, trained_pipeline_path: Path
) -> None:
    response = client.post("/predict/logistic", json={"text": "!!!"})

    assert response.status_code == 422
    assert "blank" in str(response.json()["detail"]).lower()


def test_missing_pipeline_returns_503(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(inference, "MODEL_PATH", tmp_path / "missing.joblib")
    inference.clear_pipeline_cache()

    response = client.post(
        "/predict/logistic", json={"text": "the invoice total is incorrect"}
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "train.py" in detail
    assert "not available" in detail.lower()


def test_unexpected_pipeline_error_returns_500(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_inference(_: str) -> dict[str, object]:
        raise RuntimeError("simulated pipeline failure")

    monkeypatch.setattr(main_module, "predict_ticket_category_pipeline", fail_inference)

    response = client.post(
        "/predict/logistic", json={"text": "the invoice total is incorrect"}
    )

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "unexpected error" in detail.lower()
    assert "simulated pipeline failure" not in detail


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
    client: TestClient,
    trained_pipeline_path: Path,
    payload: dict[str, object],
) -> None:
    response = client.post("/predict/logistic", json=payload)

    assert response.status_code == 422


def test_day3_predict_route_still_works(
    client: TestClient,
    trained_artifacts: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(day3_inference, "ARTIFACT_DIR", trained_artifacts)

    response = client.post(
        "/predict", json={"text": "the invoice total is incorrect"}
    )

    assert response.status_code == 200
    assert response.json()["predicted_category"] in EXPECTED_CATEGORIES


def test_openapi_includes_logistic_route(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()

    assert "/predict/logistic" in spec["paths"]
    assert "/predict" in spec["paths"]
