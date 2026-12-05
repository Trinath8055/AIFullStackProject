"""Tests for the Day 3 training pipeline."""

from pathlib import Path

import pandas as pd
import pytest

import train_model as training
from models import predict as inference


def test_missing_text_column_raises_readable_error() -> None:
    dataframe = pd.DataFrame({"category": ["billing", "technical"]})

    with pytest.raises(training.TrainingDataError, match="model_text"):
        training.prepare_training_data(dataframe)


def test_missing_category_column_raises_readable_error() -> None:
    dataframe = pd.DataFrame({"model_text": ["invoice is wrong", "app crashes"]})

    with pytest.raises(training.TrainingDataError, match="category"):
        training.prepare_training_data(dataframe)


def test_blank_text_and_labels_are_dropped() -> None:
    dataframe = pd.DataFrame(
        {
            "model_text": ["invoice is wrong", "   ", "app crashes", "login fails"],
            "category": ["billing", "technical", "", "authentication"],
        }
    )

    prepared = training.prepare_training_data(dataframe)

    assert prepared.input_rows == 4
    assert prepared.dropped_rows == 2
    assert len(prepared.dataframe) == 2
    assert set(prepared.dataframe[training.TARGET_COLUMN]) == {
        "Account",
        "Billing",
    }


def test_category_mapping_is_deterministic() -> None:
    source = pd.Series(
        [
            "billing",
            "authentication",
            "permissions",
            "integration",
            "deployment",
            "performance",
            "data",
            "notifications",
            "ui",
            "general",
            "other",
        ]
    )

    first = training.map_categories(source)
    second = training.map_categories(source)

    assert first.tolist() == [
        "Billing",
        "Account",
        "Account",
        "Technical",
        "Technical",
        "Technical",
        "Technical",
        "Technical",
        "Technical",
        "General",
        "General",
    ]
    assert first.tolist() == second.tolist()


def test_unknown_category_raises_readable_error() -> None:
    with pytest.raises(training.TrainingDataError, match="mystery"):
        training.map_categories(pd.Series(["billing", "mystery"]))


def test_one_class_dataset_fails_with_actionable_message() -> None:
    dataframe = pd.DataFrame(
        {
            "model_text": ["invoice one", "invoice two", "invoice three"],
            "category": ["billing", "billing", "billing"],
        }
    )

    with pytest.raises(training.TrainingDataError, match="at least two"):
        training.prepare_training_data(dataframe)


def test_fixed_seed_split_is_deterministic(
    training_dataframe: pd.DataFrame,
) -> None:
    prepared = training.prepare_training_data(training_dataframe)

    first = training.split_dataset(prepared.dataframe)
    second = training.split_dataset(prepared.dataframe)

    assert first.train.index.tolist() == second.train.index.tolist()
    assert first.test.index.tolist() == second.test.index.tolist()
    assert first.train[training.TEXT_COLUMN].tolist() == second.train[
        training.TEXT_COLUMN
    ].tolist()


def test_singleton_class_is_held_in_training() -> None:
    rows = [
        {"model_text": "invoice total is wrong", "category": "billing"},
        {"model_text": "duplicate charge on the card", "category": "billing"},
        {"model_text": "refund is missing", "category": "billing"},
        {"model_text": "invoice tax is blank", "category": "billing"},
        {"model_text": "cannot log in", "category": "authentication"},
        {"model_text": "account is locked", "category": "authentication"},
        {"model_text": "password reset failed", "category": "authentication"},
        {"model_text": "permission denied", "category": "permissions"},
        {"model_text": "api gateway timeout", "category": "integration"},
        {"model_text": "deployment failed", "category": "deployment"},
        {"model_text": "inventory page is slow", "category": "performance"},
        {"model_text": "dashboard button is broken", "category": "ui"},
        {"model_text": "where is the user guide", "category": "general"},
    ]
    prepared = training.prepare_training_data(pd.DataFrame(rows))

    split = training.split_dataset(prepared.dataframe)

    assert split.singleton_classes == ("General",)
    assert "General" in set(split.train[training.TARGET_COLUMN])
    assert "General" not in set(split.test[training.TARGET_COLUMN])


def test_successful_training_saves_both_artifacts(
    training_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "processed.csv"
    training_dataframe.to_csv(data_path, index=False)
    artifact_dir = tmp_path / "artifacts"

    result = training.run_training(data_path=data_path, artifact_dir=artifact_dir)

    model_path = artifact_dir / training.MODEL_FILENAME
    vectorizer_path = artifact_dir / training.VECTORIZER_FILENAME
    assert model_path.is_file() and model_path.stat().st_size > 0
    assert vectorizer_path.is_file() and vectorizer_path.stat().st_size > 0
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["reloaded_prediction"]["predicted_category"] in {
        "Account",
        "Billing",
        "General",
        "Technical",
    }


def test_reloaded_artifacts_can_predict(trained_artifacts: Path) -> None:
    result = inference.predict_ticket_category(
        "the invoice total is incorrect",
        artifact_dir=trained_artifacts,
    )

    assert result["predicted_category"] in {
        "Account",
        "Billing",
        "General",
        "Technical",
    }
    assert result["confidence"] is not None
    assert 0.0 <= result["confidence"] <= 1.0
    probabilities = result["class_probabilities"]
    assert probabilities is not None
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6


def test_failed_training_does_not_create_artifacts(tmp_path: Path) -> None:
    dataframe = pd.DataFrame(
        {
            "model_text": ["invoice one", "invoice two"],
            "category": ["billing", "billing"],
        }
    )
    data_path = tmp_path / "bad.csv"
    dataframe.to_csv(data_path, index=False)
    artifact_dir = tmp_path / "artifacts"

    with pytest.raises(training.TrainingDataError):
        training.run_training(data_path=data_path, artifact_dir=artifact_dir)

    assert not artifact_dir.exists()


def test_missing_processed_file_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="preprocess.py"):
        training.load_processed_data(tmp_path / "missing.csv")
