"""Tests for the Day 4 Logistic Regression prediction API."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import config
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
        "manual_review",
        "review_required",
        "top_features",
    }
    assert body["predicted_category"] in EXPECTED_CATEGORIES
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["manual_review"] is (
        body["confidence"] < config.REVIEW_THRESHOLD
    )
    assert body["review_required"] is body["manual_review"]

    top_features = body["top_features"]
    assert isinstance(top_features, list)
    assert len(top_features) <= 5
    assert all(set(feature) == {"token", "importance"} for feature in top_features)
    assert all(feature["importance"] > 0 for feature in top_features)
    assert top_features == sorted(
        top_features, key=lambda feature: feature["importance"], reverse=True
    )

    probabilities = body["class_probabilities"]
    assert set(probabilities) == EXPECTED_CATEGORIES
    assert all(0.0 <= score <= 1.0 for score in probabilities.values())
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6
    assert body["confidence"] == pytest.approx(
        probabilities[body["predicted_category"]]
    )


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [
        (0.0, True),
        (0.5999, True),
        (0.60, False),
        (0.6001, False),
        (1.0, False),
    ],
)
def test_manual_review_threshold_boundary(
    confidence: float, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "REVIEW_THRESHOLD", 0.60)
    assert inference.requires_manual_review(confidence) is expected


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_manual_review_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        inference.requires_manual_review(confidence)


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
    body = response.json()
    assert body["predicted_category"] in EXPECTED_CATEGORIES
    assert set(body) == {
        "predicted_category",
        "confidence",
        "class_probabilities",
    }


def test_openapi_includes_logistic_route(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()

    assert "/predict/logistic" in spec["paths"]
    assert "/predict" in spec["paths"]
    schema = spec["components"]["schemas"]["LogisticPredictionResponse"]
    assert "manual_review" in schema["properties"]
    assert schema["properties"]["manual_review"]["type"] == "boolean"
    assert "review_required" in schema["properties"]
    assert "top_features" in schema["properties"]


def test_save_pipeline_clears_stale_cached_pipeline(tmp_path: Path) -> None:
    """A retrained pipeline saved to the same path must be loaded next time."""
    model_path = tmp_path / "model.joblib"

    first = day4_training.build_pipeline()
    first.fit(
        ["alpha one", "alpha two", "beta one", "beta two"],
        ["Alpha", "Alpha", "Beta", "Beta"],
    )
    day4_training.save_pipeline(first, model_path)
    first_loaded = inference.load_pipeline(model_path)

    assert [
        str(label) for label in first_loaded.named_steps["classifier"].classes_
    ] == ["Alpha", "Beta"]

    second = day4_training.build_pipeline()
    second.fit(
        ["gamma one", "gamma two", "delta one", "delta two"],
        ["Gamma", "Gamma", "Delta", "Delta"],
    )
    day4_training.save_pipeline(second, model_path)
    second_loaded = inference.load_pipeline(model_path)

    assert [
        str(label) for label in second_loaded.named_steps["classifier"].classes_
    ] == ["Delta", "Gamma"]
    assert second_loaded is not first_loaded
    inference.clear_pipeline_cache()
