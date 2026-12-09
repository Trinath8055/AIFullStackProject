"""Day 5 held-out validation analysis for the saved Logistic Regression model.

The project has no separate validation CSV. Day 5 deliberately reuses the
same deterministic 25% held-out split created by ``train_model.split_dataset``
and used for Day 4 evaluation. Those rows are excluded from training; the
validation labels are used only for comparison, never as model inputs.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Allow both `python -m analysis.validation_analysis` and
# `python analysis/validation_analysis.py` without installing the project.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

import config
from models.pipeline_predict import (
    PipelineArtifactsNotFound,
    PipelineInferenceError,
    get_review_threshold,
    load_pipeline,
)
from preprocess import normalize_text
from train_model import (
    TARGET_COLUMN,
    TEXT_COLUMN,
    TrainingDataError,
    load_processed_data,
    prepare_training_data,
    split_dataset,
)

BASE_DIR = Path(__file__).resolve().parent.parent
VALIDATION_DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
VALIDATION_SOURCE = (
    "deterministic 25% held-out test split of data/processed_tickets.csv "
    "(random_state=42); never part of model training"
)
MODEL_NAME = "tfidf_logistic_regression"
DEFAULT_LOW_CONFIDENCE_LIMIT = 10


class ValidationAnalysisError(RuntimeError):
    """Raised when validation data or the saved model cannot be analyzed."""


def load_validation_split(path: Path | None = None) -> pd.DataFrame:
    """Load the held-out validation rows from the processed dataset."""
    resolved_path = VALIDATION_DATA_PATH if path is None else Path(path)

    try:
        raw_data = load_processed_data(resolved_path)
    except FileNotFoundError as exc:
        raise ValidationAnalysisError(
            f"Validation dataset not found: {resolved_path}. "
            "Run `python preprocess.py` first."
        ) from exc
    except TrainingDataError as exc:
        raise ValidationAnalysisError(
            f"Validation dataset is unreadable: {exc}"
        ) from exc

    try:
        prepared = prepare_training_data(raw_data)
        split = split_dataset(prepared.dataframe)
    except (TrainingDataError, ValueError) as exc:
        raise ValidationAnalysisError(
            f"Validation data could not be prepared: {exc}"
        ) from exc

    if split.test.empty:
        raise ValidationAnalysisError(
            "The held-out validation split contains no rows."
        )
    return split.test.reset_index(drop=True)


def _validate_label_sequence(values: Sequence[object], field: str) -> list[str]:
    """Convert labels to strings and reject missing values."""
    labels: list[str] = []
    for value in values:
        text = "" if value is None else str(value).strip()
        if not text:
            raise ValueError(f"{field} must not contain blank labels.")
        labels.append(text)
    return labels


def _validate_confidence_sequence(
    values: Sequence[object],
) -> list[float]:
    """Convert confidences to finite floats in [0, 1]."""
    scores: list[float] = []
    for value in values:
        if isinstance(value, bool):
            raise ValueError("Confidence values must be numbers between 0 and 1.")
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Confidence values must be numbers between 0 and 1."
            ) from exc
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("Confidence values must be between 0 and 1.")
        scores.append(score)
    return scores


def _ordered_classes(
    model_classes: Sequence[str] | None,
    actual_labels: Sequence[str],
    predicted_labels: Sequence[str],
) -> list[str]:
    """Preserve model class order, then append any unexpected observed labels."""
    ordered: list[str] = []
    seen: set[str] = set()

    if model_classes is not None:
        for label in model_classes:
            text = str(label)
            if text not in seen:
                seen.add(text)
                ordered.append(text)

    for label in sorted(set(actual_labels) | set(predicted_labels)):
        if label not in seen:
            seen.add(label)
            ordered.append(label)
    return ordered


def summarize_predictions(
    actual_labels: Sequence[object],
    predicted_labels: Sequence[object],
    confidences: Sequence[object],
    texts: Sequence[object],
    model_classes: Sequence[str] | None = None,
    threshold: float | None = None,
    low_confidence_limit: int = DEFAULT_LOW_CONFIDENCE_LIMIT,
) -> dict[str, Any]:
    """Build all Day 5 validation metrics from aligned prediction rows.

    This pure function is separate from model loading so the class-wise,
    misclassification, and low-confidence calculations can be tested with
    small known inputs.
    """
    if threshold is None:
        threshold = get_review_threshold()
    else:
        threshold = config.validate_review_threshold(threshold)

    if (
        isinstance(low_confidence_limit, bool)
        or not isinstance(low_confidence_limit, int)
        or low_confidence_limit < 0
    ):
        raise ValueError("low_confidence_limit must be a non-negative integer.")

    actual = _validate_label_sequence(actual_labels, "actual_labels")
    predicted = _validate_label_sequence(predicted_labels, "predicted_labels")
    scores = _validate_confidence_sequence(confidences)

    text_values = [
        "" if value is None else str(value) for value in texts
    ]

    lengths = {
        len(actual),
        len(predicted),
        len(scores),
        len(text_values),
    }
    if len(lengths) != 1:
        raise ValueError(
            "actual_labels, predicted_labels, confidences, and texts "
            "must have the same length."
        )

    classes = _ordered_classes(model_classes, actual, predicted)
    total_samples = len(actual)
    correct_count = sum(
        1 for expected, observed in zip(actual, predicted, strict=True)
        if expected == observed
    )

    class_wise_accuracy: dict[str, dict[str, Any]] = {}
    for label in classes:
        total = sum(1 for expected in actual if expected == label)
        correct = sum(
            1
            for expected, observed in zip(actual, predicted, strict=True)
            if expected == label and observed == label
        )
        class_wise_accuracy[label] = {
            "total": total,
            "correct": correct,
            # None means "not measurable"; 0.0 means "measured and wrong".
            "accuracy": round(correct / total, 6) if total else None,
        }

    pair_counts = Counter(
        (expected, observed)
        for expected, observed in zip(actual, predicted, strict=True)
        if expected != observed
    )
    common_pairs = [
        {"actual": expected, "predicted": observed, "count": count}
        for (expected, observed), count in sorted(
            pair_counts.items(),
            key=lambda item: (-item[1], item[0][0], item[0][1]),
        )
    ]

    low_confidence_indices = [
        index for index, score in enumerate(scores) if score < threshold
    ]
    low_confidence_indices.sort(key=lambda index: (scores[index], index))

    low_examples = [
        {
            "text": text_values[index],
            "actual_label": actual[index],
            "predicted_label": predicted[index],
            "confidence": round(scores[index], 6),
            "correct": actual[index] == predicted[index],
        }
        for index in low_confidence_indices[:low_confidence_limit]
    ]

    return {
        "total_validation_samples": total_samples,
        "correct_predictions": correct_count,
        "incorrect_predictions": total_samples - correct_count,
        "overall_accuracy": (
            round(correct_count / total_samples, 6)
            if total_samples
            else None
        ),
        "class_wise_accuracy": class_wise_accuracy,
        "common_misclassification_pairs": common_pairs,
        "low_confidence_count": len(low_confidence_indices),
        "low_confidence_examples": low_examples,
        "review_threshold": threshold,
    }


def analyze_validation(
    data_path: Path | None = None,
    model_path: Path | None = None,
    threshold: float | None = None,
    low_confidence_limit: int = DEFAULT_LOW_CONFIDENCE_LIMIT,
) -> dict[str, Any]:
    """Run the saved model over the held-out split and return real metrics."""
    validation_data = load_validation_split(data_path)

    try:
        pipeline = load_pipeline(model_path)
    except PipelineArtifactsNotFound as exc:
        raise ValidationAnalysisError(str(exc)) from exc
    except PipelineInferenceError as exc:
        raise ValidationAnalysisError(
            f"Saved pipeline could not be loaded: {exc}"
        ) from exc

    texts = [
        normalize_text(value)
        for value in validation_data[TEXT_COLUMN].tolist()
    ]
    if any(not text for text in texts):
        raise ValidationAnalysisError(
            "Validation data contains a blank model_text value."
        )

    actual_labels = [str(value) for value in validation_data[TARGET_COLUMN]]

    try:
        predictions = pipeline.predict(texts)
        probabilities = pipeline.predict_proba(texts)
    except Exception as exc:
        raise ValidationAnalysisError(
            f"Validation prediction failed: {exc}"
        ) from exc

    classifier = pipeline.named_steps.get("classifier")
    classes = [str(label) for label in getattr(classifier, "classes_", [])]
    if not classes:
        raise ValidationAnalysisError(
            "The saved pipeline does not expose classifier classes."
        )
    if len(predictions) != len(texts):
        raise ValidationAnalysisError(
            "Validation prediction count does not match the validation rows."
        )
    if len(probabilities) != len(texts) or len(probabilities[0]) != len(classes):
        raise ValidationAnalysisError(
            "Validation probability shape does not match the model classes."
        )

    predicted_labels: list[str] = []
    confidences: list[float] = []
    for index, raw_prediction in enumerate(predictions):
        predicted_label = str(raw_prediction)
        if predicted_label not in classes:
            raise ValidationAnalysisError(
                f"Predicted class {predicted_label!r} is not in model classes."
            )
        predicted_labels.append(predicted_label)
        confidences.append(
            float(probabilities[index][classes.index(predicted_label)])
        )

    summary = summarize_predictions(
        actual_labels=actual_labels,
        predicted_labels=predicted_labels,
        confidences=confidences,
        texts=texts,
        model_classes=classes,
        threshold=threshold,
        low_confidence_limit=low_confidence_limit,
    )
    summary["validation_source"] = VALIDATION_SOURCE
    summary["model"] = MODEL_NAME
    return summary


def main() -> None:
    """Print the actual validation summary for local inspection."""
    try:
        summary = analyze_validation()
    except ValidationAnalysisError as exc:
        raise SystemExit(f"Validation analysis failed: {exc}") from exc
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
