"""Shared model evaluation for Day 6 model comparison.

Both the old and the newly retrained pipeline are evaluated with this exact
function on the same held-out rows, so the comparison uses one consistent
metric definition.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from train_model import TARGET_COLUMN, TEXT_COLUMN


class ModelEvaluationError(ValueError):
    """Raised when a pipeline cannot be evaluated on the supplied data."""


def evaluate_pipeline(
    pipeline: Any,
    test_data: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
    target_column: str = TARGET_COLUMN,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Return accuracy, macro P/R/F1, per-class metrics, and a matrix.

    ``labels`` can pin the class set shared by an old/new comparison. Without
    it, the evaluated pipeline's own classes are used.
    """
    if test_data.empty:
        raise ModelEvaluationError("Evaluation data must contain at least one row.")
    missing = [
        column for column in (text_column, target_column)
        if column not in test_data.columns
    ]
    if missing:
        raise ModelEvaluationError(
            f"Evaluation data is missing columns: {', '.join(missing)}"
        )

    try:
        predictions = pipeline.predict(test_data[text_column].astype(str))
        raw_classes = pipeline.named_steps["classifier"].classes_
    except Exception as exc:
        raise ModelEvaluationError(f"Could not evaluate the pipeline: {exc}") from exc

    labels = (
        [str(label) for label in raw_classes]
        if labels is None
        else [str(label) for label in labels]
    )
    if not labels:
        raise ModelEvaluationError("Evaluation labels must not be empty.")
    if len(set(labels)) != len(labels):
        raise ModelEvaluationError("Evaluation labels must be unique.")
    actual = [str(value) for value in test_data[target_column].tolist()]
    predicted = [str(value) for value in predictions]

    precision, recall, f1, support = precision_recall_fscore_support(
        actual,
        predicted,
        labels=labels,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        actual,
        predicted,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for index, label in enumerate(labels):
        per_class[label] = {
            "precision": round(float(precision[index]), 6),
            "recall": round(float(recall[index]), 6),
            "f1": round(float(f1[index]), 6),
            "support": int(support[index]),
        }

    report = classification_report(
        actual,
        predicted,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(float(accuracy_score(actual, predicted)), 6),
        "macro_precision": round(float(macro_precision), 6),
        "macro_recall": round(float(macro_recall), 6),
        "macro_f1": round(float(macro_f1), 6),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=labels
        ).tolist(),
        "labels": labels,
        "test_samples": len(actual),
        "classification_report": report,
    }


def metric_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    """Return the compact metrics shape stored in the model registry."""
    return {
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "test_samples": metrics["test_samples"],
        "labels": list(metrics["labels"]),
    }
