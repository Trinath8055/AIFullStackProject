"""Tests for Day 5 explainable predictions and the review threshold."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.sparse import csr_matrix
from sklearn.pipeline import Pipeline

import app.main as main_module
import config
import train as day4_training
import train_model as day3_training
from models import pipeline_predict as inference
from preprocess import normalize_text

EXPECTED_CATEGORIES = {"Account", "Billing", "General", "Technical"}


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
    """Train a small real Day 4 pipeline and point inference at it."""
    prepared = day3_training.prepare_training_data(training_dataframe)
    split = day3_training.split_dataset(prepared.dataframe)
    pipeline, _ = day4_training.train_and_evaluate(split.train, split.test)

    model_path = tmp_path / "model.joblib"
    day4_training.save_pipeline(pipeline, model_path)

    monkeypatch.setattr(inference, "MODEL_PATH", model_path)
    inference.clear_pipeline_cache()
    yield model_path
    inference.clear_pipeline_cache()


def test_default_review_threshold_is_point_six() -> None:
    assert config.DEFAULT_REVIEW_THRESHOLD == 0.60
    assert config.validate_review_threshold(0.60) == 0.60
    assert 0.0 <= config.REVIEW_THRESHOLD <= 1.0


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
def test_review_threshold_boundary(
    confidence: float,
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "REVIEW_THRESHOLD", 0.60)
    assert inference.requires_review(confidence) is expected


@pytest.mark.parametrize("confidence", [-0.01, 1.01, float("nan")])
def test_review_flag_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        inference.requires_review(confidence)


@pytest.mark.parametrize("value", [-0.1, 1.1, "not-a-number", float("inf")])
def test_invalid_review_threshold_is_rejected(value: object) -> None:
    with pytest.raises(config.ConfigurationError):
        config.validate_review_threshold(value)


def test_environment_can_override_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(config.REVIEW_THRESHOLD_ENV_VAR, "0.75")
    assert config.load_review_threshold() == 0.75

    monkeypatch.setenv(config.REVIEW_THRESHOLD_ENV_VAR, "invalid")
    with pytest.raises(config.ConfigurationError):
        config.load_review_threshold()


def test_explanation_uses_actual_model_prediction(
    trained_pipeline_path: Path,
) -> None:
    text = "billing invoice duplicate charge for the same subscription"
    explanation = inference.get_prediction_explanation(text)

    assert set(explanation) == {
        "predicted_label",
        "confidence",
        "top_features",
        "review_required",
    }
    assert explanation["predicted_label"] in EXPECTED_CATEGORIES
    assert 0.0 <= explanation["confidence"] <= 1.0
    assert explanation["review_required"] is (
        explanation["confidence"] < config.REVIEW_THRESHOLD
    )

    pipeline = inference.load_pipeline()
    direct = pipeline.predict([normalize_text(text)])[0]
    probabilities = pipeline.predict_proba([normalize_text(text)])[0]
    classes = [str(label) for label in pipeline.named_steps["classifier"].classes_]
    assert explanation["predicted_label"] == str(direct)
    assert explanation["confidence"] == pytest.approx(
        float(probabilities[classes.index(str(direct))])
    )


def test_explanation_tokens_come_from_real_vocabulary(
    trained_pipeline_path: Path,
) -> None:
    explanation = inference.get_prediction_explanation(
        "invoice export times out and returns an error"
    )
    top_features = explanation["top_features"]

    assert isinstance(top_features, list)
    assert len(top_features) <= inference.MAX_EXPLANATION_FEATURES
    assert top_features == sorted(
        top_features, key=lambda feature: feature["importance"], reverse=True
    )

    pipeline = inference.load_pipeline()
    vocabulary = set(pipeline.named_steps["tfidf"].get_feature_names_out())
    for feature in top_features:
        assert set(feature) == {"token", "importance"}
        assert feature["token"] in vocabulary
        assert feature["importance"] > 0


def test_explanation_matches_manual_contribution_calculation(
    trained_pipeline_path: Path,
) -> None:
    text = "billing invoice duplicate charge for the same subscription"
    explanation = inference.get_prediction_explanation(text)
    pipeline = inference.load_pipeline()
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    classes = [str(label) for label in classifier.classes_]
    class_index = classes.index(explanation["predicted_label"])

    matrix = vectorizer.transform([normalize_text(text)]).tocsr()
    names = vectorizer.get_feature_names_out()
    coefficients = np.asarray(classifier.coef_)
    coefficient_row = (
        coefficients[class_index]
        if coefficients.shape[0] == len(classes)
        else coefficients[0]
        if class_index == 1
        else -coefficients[0]
    )
    row = matrix[0]
    expected = sorted(
        (
            (str(names[index]), float(value) * float(coefficient_row[index]))
            for index, value in zip(row.indices, row.data, strict=True)
            if float(value) * float(coefficient_row[index]) > 0
        ),
        key=lambda item: item[1],
        reverse=True,
    )[: inference.MAX_EXPLANATION_FEATURES]

    assert [
        (feature["token"], feature["importance"])
        for feature in explanation["top_features"]
    ] == [(token, round(score, 6)) for token, score in expected]


def test_saved_artifact_is_a_complete_pipeline() -> None:
    """The explanation logic targets one complete scikit-learn Pipeline."""
    pipeline = inference.load_pipeline()

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["tfidf", "classifier"]
    assert type(pipeline.named_steps["tfidf"]).__name__ == "TfidfVectorizer"
    assert (
        type(pipeline.named_steps["classifier"]).__name__
        == "LogisticRegression"
    )

    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    classes = [str(label) for label in classifier.classes_]
    assert classes == sorted(config.SUPPORTED_LABELS)
    assert np.asarray(classifier.coef_).shape == (
        len(classes),
        len(vectorizer.get_feature_names_out()),
    )


def test_binary_coefficient_order_is_handled() -> None:
    class FakeBinaryClassifier:
        coef_ = np.array([[2.0, -1.0]])
        classes_ = np.array(["Account", "Billing"])

    positive = inference._coefficients_for_class(
        FakeBinaryClassifier(), class_index=1, class_count=2
    )
    negative = inference._coefficients_for_class(
        FakeBinaryClassifier(), class_index=0, class_count=2
    )

    assert np.array_equal(positive, np.array([2.0, -1.0]))
    assert np.array_equal(negative, np.array([-2.0, 1.0]))


def test_multiclass_coefficient_row_matches_class_order() -> None:
    class FakeClassifier:
        classes_ = np.array(["Account", "Billing", "General", "Technical"])
        coef_ = np.array(
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
        )

    rows = [
        inference._coefficients_for_class(FakeClassifier(), index, 4)
        for index in range(4)
    ]

    assert [float(row[0]) for row in rows] == [1.0, 2.0, 3.0, 4.0]


def test_non_positive_and_non_finite_contributions_are_excluded() -> None:
    class FakeVectorizer:
        def transform(self, texts: object) -> object:
            return csr_matrix([[1.0, 2.0, 1.0, 1.0]])

        def get_feature_names_out(self) -> np.ndarray:
            return np.array(
                ["positive_token", "negative_token", "nan_token", "inf_token"]
            )

    class FakeClassifier:
        classes_ = np.array(["Account", "Billing"])
        coef_ = np.array([[1.0, -1.0, float("nan"), float("inf")]])

    class FakePipeline:
        named_steps = {
            "tfidf": FakeVectorizer(),
            "classifier": FakeClassifier(),
        }

    features = inference._top_feature_contributions(
        FakePipeline(), "ignored", "Billing", top_n=5
    )

    assert features == [{"token": "positive_token", "importance": 1.0}]


def test_explanation_top_n_is_validated(trained_pipeline_path: Path) -> None:
    limited = inference.get_prediction_explanation(
        "billing invoice duplicate charge", top_n=2
    )
    assert len(limited["top_features"]) <= 2

    with pytest.raises(ValueError, match="top_n"):
        inference.get_prediction_explanation("billing invoice", top_n=0)

    with pytest.raises(ValueError, match="top_n"):
        inference.get_prediction_explanation("billing invoice", top_n=21)


def test_out_of_vocabulary_text_does_not_fabricate_tokens(
    trained_pipeline_path: Path,
) -> None:
    explanation = inference.get_prediction_explanation(
        "zzzzunseenword qqqqanotherunknown"
    )

    assert explanation["predicted_label"] in EXPECTED_CATEGORIES
    assert explanation["top_features"] == []


@pytest.mark.parametrize("text", ["", "   ", "!!!", None, 123])
def test_explanation_rejects_blank_or_invalid_text(
    trained_pipeline_path: Path, text: object
) -> None:
    with pytest.raises(ValueError):
        inference.get_prediction_explanation(text)  # type: ignore[arg-type]


def test_prediction_endpoint_threshold_is_configurable(
    client: TestClient,
    trained_pipeline_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {"text": "billing invoice duplicate charge"}

    monkeypatch.setattr(config, "REVIEW_THRESHOLD", 0.99)
    strict = client.post("/predict/logistic", json=payload)
    assert strict.status_code == 200
    assert strict.json()["review_required"] is True

    monkeypatch.setattr(config, "REVIEW_THRESHOLD", 0.0)
    permissive = client.post("/predict/logistic", json=payload)
    assert permissive.status_code == 200
    assert permissive.json()["review_required"] is False
    assert permissive.json()["manual_review"] is False
