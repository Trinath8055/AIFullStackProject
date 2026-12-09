"""Tests for Day 5 held-out validation analysis and the summary endpoint."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import analysis.validation_analysis as analysis_module
import app.main as main_module
import config
import train as day4_training
import train_model as day3_training
from models import pipeline_predict as inference
from preprocess import normalize_text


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
    """Train a real pipeline on the fixture data and point inference at it."""
    prepared = day3_training.prepare_training_data(training_dataframe)
    split = day3_training.split_dataset(prepared.dataframe)
    pipeline, _ = day4_training.train_and_evaluate(split.train, split.test)

    model_path = tmp_path / "model.joblib"
    day4_training.save_pipeline(pipeline, model_path)

    monkeypatch.setattr(inference, "MODEL_PATH", model_path)
    inference.clear_pipeline_cache()
    yield model_path
    inference.clear_pipeline_cache()


@pytest.fixture
def validation_csv(
    training_dataframe,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Write fixture data and point analysis at it."""
    path = tmp_path / "processed_tickets.csv"
    training_dataframe.to_csv(path, index=False)
    monkeypatch.setattr(analysis_module, "VALIDATION_DATA_PATH", path)
    return path


def test_summarize_predictions_calculates_class_metrics_and_pairs() -> None:
    summary = analysis_module.summarize_predictions(
        actual_labels=["Account", "Account", "Billing", "Technical", "Technical"],
        predicted_labels=[
            "Account",
            "Technical",
            "Technical",
            "Technical",
            "Account",
        ],
        confidences=[0.9, 0.4, 0.8, 0.59, 0.95],
        texts=["a", "b", "c", "d", "e"],
        model_classes=["Account", "Billing", "General", "Technical"],
        threshold=0.60,
        low_confidence_limit=10,
    )

    assert summary["total_validation_samples"] == 5
    assert summary["correct_predictions"] == 2
    assert summary["incorrect_predictions"] == 3
    assert summary["overall_accuracy"] == pytest.approx(0.4)
    assert summary["review_threshold"] == 0.60

    assert summary["class_wise_accuracy"]["Account"] == {
        "total": 2,
        "correct": 1,
        "accuracy": 0.5,
    }
    assert summary["class_wise_accuracy"]["Billing"] == {
        "total": 1,
        "correct": 0,
        "accuracy": 0.0,
    }
    assert summary["class_wise_accuracy"]["Technical"] == {
        "total": 2,
        "correct": 1,
        "accuracy": 0.5,
    }
    # General has no validation samples: unavailable, not 0%.
    assert summary["class_wise_accuracy"]["General"] == {
        "total": 0,
        "correct": 0,
        "accuracy": None,
    }

    assert summary["common_misclassification_pairs"] == [
        {"actual": "Account", "predicted": "Technical", "count": 1},
        {"actual": "Billing", "predicted": "Technical", "count": 1},
        {"actual": "Technical", "predicted": "Account", "count": 1},
    ]

    assert summary["low_confidence_count"] == 2
    examples = summary["low_confidence_examples"]
    assert [example["confidence"] for example in examples] == [0.4, 0.59]
    assert [example["correct"] for example in examples] == [False, True]


def test_empty_validation_has_unavailable_metrics_not_zero() -> None:
    summary = analysis_module.summarize_predictions(
        actual_labels=[],
        predicted_labels=[],
        confidences=[],
        texts=[],
        model_classes=["Account", "Technical"],
        threshold=0.60,
    )

    assert summary["total_validation_samples"] == 0
    assert summary["overall_accuracy"] is None
    assert summary["class_wise_accuracy"]["Account"]["accuracy"] is None
    assert summary["class_wise_accuracy"]["Account"]["total"] == 0
    assert summary["low_confidence_count"] == 0
    assert summary["low_confidence_examples"] == []
    assert summary["common_misclassification_pairs"] == []


def test_unsupported_actual_class_is_reported_without_crashing() -> None:
    summary = analysis_module.summarize_predictions(
        actual_labels=["Refunds"],
        predicted_labels=["Technical"],
        confidences=[0.2],
        texts=["refund ticket"],
        model_classes=["Account", "Technical"],
        threshold=0.60,
    )

    assert summary["overall_accuracy"] == 0.0
    assert summary["class_wise_accuracy"]["Refunds"] == {
        "total": 1,
        "correct": 0,
        "accuracy": 0.0,
    }
    assert summary["class_wise_accuracy"]["Account"]["accuracy"] is None
    assert summary["common_misclassification_pairs"] == [
        {"actual": "Refunds", "predicted": "Technical", "count": 1}
    ]


def test_summarize_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        analysis_module.summarize_predictions(
            actual_labels=["Account"],
            predicted_labels=["Account", "Technical"],
            confidences=[0.5],
            texts=["one"],
            threshold=0.60,
        )


def test_low_confidence_limit_keeps_most_uncertain_examples() -> None:
    summary = analysis_module.summarize_predictions(
        actual_labels=["Account", "Account", "Account"],
        predicted_labels=["Account", "Account", "Account"],
        confidences=[0.5, 0.2, 0.4],
        texts=["first", "second", "third"],
        threshold=0.60,
        low_confidence_limit=2,
    )

    assert summary["low_confidence_count"] == 3
    assert [example["text"] for example in summary["low_confidence_examples"]] == [
        "second",
        "third",
    ]


def test_load_validation_split_uses_held_out_rows(
    trained_pipeline_path: Path, validation_csv: Path
) -> None:
    split = analysis_module.load_validation_split()

    assert not split.empty
    assert {"model_text", "target_category"}.issubset(split.columns)
    assert len(split) < 22  # fixture data has 22 rows, 25% is held out


def test_validation_rows_belong_to_test_split_not_training(
    validation_csv: Path,
) -> None:
    raw_data = day3_training.load_processed_data(validation_csv)
    prepared = day3_training.prepare_training_data(raw_data)
    split = day3_training.split_dataset(prepared.dataframe)
    validation = analysis_module.load_validation_split()

    assert set(split.train.index).isdisjoint(split.test.index)
    assert validation["model_text"].tolist() == split.test["model_text"].tolist()
    assert validation["target_category"].tolist() == split.test[
        "target_category"
    ].tolist()


def test_analyze_validation_matches_manual_predictions(
    trained_pipeline_path: Path, validation_csv: Path
) -> None:
    split = analysis_module.load_validation_split()
    pipeline = inference.load_pipeline()
    texts = [normalize_text(value) for value in split["model_text"]]
    predictions = [str(value) for value in pipeline.predict(texts)]
    actual = [str(value) for value in split["target_category"]]
    expected_correct = sum(
        1 for expected, observed in zip(actual, predictions, strict=True)
        if expected == observed
    )

    summary = analysis_module.analyze_validation()

    assert summary["total_validation_samples"] == len(split)
    assert summary["correct_predictions"] == expected_correct
    assert summary["overall_accuracy"] == pytest.approx(
        expected_correct / len(split)
    )
    assert sum(
        metric["total"]
        for metric in summary["class_wise_accuracy"].values()
    ) == len(split)
    for metric in summary["class_wise_accuracy"].values():
        if metric["total"] == 0:
            assert metric["accuracy"] is None
        else:
            assert metric["accuracy"] == pytest.approx(
                metric["correct"] / metric["total"]
            )


def test_analysis_summary_endpoint_uses_actual_saved_model(
    client: TestClient,
) -> None:
    split = analysis_module.load_validation_split()
    pipeline = inference.load_pipeline()
    texts = [normalize_text(value) for value in split["model_text"]]
    predictions = [str(value) for value in pipeline.predict(texts)]
    actual = [str(value) for value in split["target_category"]]
    expected_correct = sum(
        1 for expected, observed in zip(actual, predictions, strict=True)
        if expected == observed
    )

    response = client.get("/analysis/summary")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "total_validation_samples",
        "correct_predictions",
        "incorrect_predictions",
        "overall_accuracy",
        "class_wise_accuracy",
        "common_misclassification_pairs",
        "low_confidence_count",
        "low_confidence_examples",
        "review_threshold",
        "validation_source",
        "model",
    }
    assert body["total_validation_samples"] == len(split)
    assert body["overall_accuracy"] == pytest.approx(
        expected_correct / len(split)
    )
    assert body["review_threshold"] == config.REVIEW_THRESHOLD
    assert set(body["class_wise_accuracy"]) == {
        "Account",
        "Billing",
        "General",
        "Technical",
    }


def test_missing_validation_data_is_handled_gracefully(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        analysis_module, "VALIDATION_DATA_PATH", tmp_path / "missing.csv"
    )

    with pytest.raises(
        analysis_module.ValidationAnalysisError, match="preprocess.py"
    ):
        analysis_module.analyze_validation()

    response = client.get("/analysis/summary")
    assert response.status_code == 503
    assert "validation analysis is unavailable" in response.json()["detail"].lower()


def test_missing_model_is_handled_gracefully(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(inference, "MODEL_PATH", tmp_path / "missing.joblib")
    inference.clear_pipeline_cache()

    with pytest.raises(
        analysis_module.ValidationAnalysisError, match="train.py"
    ):
        analysis_module.analyze_validation()

    response = client.get("/analysis/summary")
    assert response.status_code == 503
    assert "validation analysis is unavailable" in response.json()["detail"].lower()


def test_configured_threshold_is_used_by_analysis(
    trained_pipeline_path: Path,
    validation_csv: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "REVIEW_THRESHOLD", 0.99)

    split = analysis_module.load_validation_split()
    pipeline = inference.load_pipeline()
    texts = [normalize_text(value) for value in split["model_text"]]
    classes = [str(label) for label in pipeline.named_steps["classifier"].classes_]
    predictions = [str(value) for value in pipeline.predict(texts)]
    probabilities = pipeline.predict_proba(texts)
    expected_low = sum(
        1
        for index, prediction in enumerate(predictions)
        if float(probabilities[index][classes.index(prediction)]) < 0.99
    )

    summary = analysis_module.analyze_validation()

    assert summary["review_threshold"] == 0.99
    assert summary["low_confidence_count"] == expected_low
    assert all(
        example["confidence"] < 0.99
        for example in summary["low_confidence_examples"]
    )
