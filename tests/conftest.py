"""Shared fixtures for Day 3 training and prediction tests."""

from pathlib import Path

import pandas as pd
import pytest

import train_model as training

TRAINING_ROWS: list[dict[str, str]] = [
    # Billing (6)
    {"model_text": "invoice total is incorrect", "category": "billing"},
    {"model_text": "duplicate charge for the same subscription", "category": "billing"},
    {"model_text": "refund has not arrived", "category": "billing"},
    {"model_text": "tax column is blank on the invoice", "category": "billing"},
    {"model_text": "subscription price changed without notice", "category": "billing"},
    {"model_text": "payment failed at checkout", "category": "billing"},
    # Account (6)
    {"model_text": "cannot log in after password reset", "category": "authentication"},
    {"model_text": "account is locked after too many attempts", "category": "authentication"},
    {"model_text": "password reset email never arrived", "category": "authentication"},
    {"model_text": "permission denied for the monthly report", "category": "permissions"},
    {"model_text": "user cannot access the admin page", "category": "permissions"},
    {"model_text": "need to update the account email address", "category": "authentication"},
    # Technical (10)
    {"model_text": "api gateway timeout during checkout", "category": "integration"},
    {"model_text": "salesforce sync stopped after deployment", "category": "integration"},
    {"model_text": "deployment failed with a server error", "category": "deployment"},
    {"model_text": "inventory page is slow", "category": "performance"},
    {"model_text": "export hangs and returns an error", "category": "data"},
    {"model_text": "notification emails are delayed", "category": "notifications"},
    {"model_text": "dashboard button is misaligned", "category": "ui"},
    {"model_text": "database query returns no rows", "category": "data"},
    {"model_text": "cloud deployment console is down", "category": "deployment"},
    {"model_text": "mobile app crashes on login", "category": "ui"},
    # General (2)
    {"model_text": "how do i change workspace settings", "category": "general"},
    {"model_text": "where can i find the user guide", "category": "general"},
]


def make_training_dataframe() -> pd.DataFrame:
    """Return a small deterministic dataset covering all four target classes."""
    return pd.DataFrame(TRAINING_ROWS, columns=["model_text", "category"])


@pytest.fixture
def training_dataframe() -> pd.DataFrame:
    """A fresh copy of the synthetic training data."""
    return make_training_dataframe()


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train real artifacts once for the prediction API tests."""
    base_dir = tmp_path_factory.mktemp("day3_model")
    data_path = base_dir / "training.csv"
    make_training_dataframe().to_csv(data_path, index=False)

    raw_data = training.load_processed_data(data_path)
    prepared = training.prepare_training_data(raw_data)
    split = training.split_dataset(prepared.dataframe)
    model, vectorizer, _ = training.train_and_evaluate(split.train, split.test)

    artifact_dir = base_dir / "artifacts"
    training.save_artifacts(model, vectorizer, artifact_dir)
    return artifact_dir
