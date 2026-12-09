"""Inference helpers for the Day 4 TF-IDF + Logistic Regression pipeline.

The module loads the complete pipeline from ``models/model.joblib`` once and
reuses it for every prediction. It never trains a model or downloads anything.

Day 5 adds local explanations: for the predicted class, each active TF-IDF
feature is multiplied by that class's Logistic Regression coefficient. The
result is the feature's contribution to the predicted class score, not a
global feature-importance ranking.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

import config
from preprocess import normalize_text

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
DEFAULT_MODEL_PATH = MODEL_PATH

# Backward-compatible module constants. Runtime decisions read
# ``config.REVIEW_THRESHOLD`` so the value can be configured or test-overridden
# without editing the prediction module.
REVIEW_THRESHOLD = config.REVIEW_THRESHOLD
MANUAL_REVIEW_THRESHOLD = REVIEW_THRESHOLD

MAX_EXPLANATION_FEATURES = 5
MAX_EXPLANATION_FEATURES_ALLOWED = 20


class PipelineArtifactsNotFound(FileNotFoundError):
    """Raised when the saved Day 4 pipeline file is missing."""


class PipelineInferenceError(RuntimeError):
    """Raised when the loaded pipeline cannot make a prediction."""


@lru_cache(maxsize=4)
def _load_cached(model_path: str) -> Any:
    """Load and validate the pipeline once per resolved path."""
    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        raise PipelineInferenceError(
            f"Could not load the pipeline from {model_path}: {exc}"
        ) from exc

    if not hasattr(pipeline, "predict"):
        raise PipelineInferenceError(
            f"Loaded object at {model_path} does not provide predict()."
        )
    if not hasattr(pipeline, "predict_proba"):
        raise PipelineInferenceError(
            f"Loaded object at {model_path} does not provide predict_proba()."
        )
    return pipeline


def clear_pipeline_cache() -> None:
    """Clear the cached pipeline so a retrained file is loaded next time."""
    _load_cached.cache_clear()


def get_review_threshold() -> float:
    """Return the validated threshold shared by prediction and analysis."""
    return config.validate_review_threshold(config.REVIEW_THRESHOLD)


def _validate_confidence(confidence: object) -> float:
    """Return a finite confidence in [0, 1] or raise ValueError."""
    if isinstance(confidence, bool):
        raise ValueError("Confidence must be between 0 and 1.")
    try:
        score = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError("Confidence must be between 0 and 1.") from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")
    return score


def requires_manual_review(confidence: float) -> bool:
    """Return True when confidence is below the configured review threshold."""
    return _validate_confidence(confidence) < get_review_threshold()


def requires_review(confidence: float) -> bool:
    """Day 5 name for the same review rule used by predictions and analysis."""
    return requires_manual_review(confidence)


def resolve_model_path(model_path: Path | None = None) -> Path:
    """Return the explicit path, the test override, or the active registry path.

    Day 1-5 tests override the module-level ``MODEL_PATH``. That explicit
    override wins so the existing test isolation keeps working. Normal runtime
    calls with no override read the Day 6 model registry, which is how model
    activation changes predictions without a restart.
    """
    if model_path is not None:
        return Path(model_path)

    configured = Path(MODEL_PATH)
    if configured != DEFAULT_MODEL_PATH:
        return configured

    try:
        from model_registry import ModelRegistryError, get_active_artifact_path

        return get_active_artifact_path(fallback=DEFAULT_MODEL_PATH)
    except ModelRegistryError as exc:
        raise PipelineArtifactsNotFound(
            "Active pipeline model is unavailable. "
            f"{exc} Run `python train.py` or activate a valid model version."
        ) from exc


def load_pipeline(model_path: Path | None = None) -> Any:
    """Load the saved Day 4 pipeline, raising a clear error if it is missing."""
    resolved_path = resolve_model_path(model_path)
    if not resolved_path.is_file():
        raise PipelineArtifactsNotFound(
            f"Pipeline model not found: {resolved_path}. "
            "Run `python train.py` first."
        )
    return _load_cached(str(resolved_path.resolve()))


def _validate_top_n(top_n: int) -> int:
    """Validate the requested number of explanation features."""
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise ValueError("top_n must be an integer.")
    if not 1 <= top_n <= MAX_EXPLANATION_FEATURES_ALLOWED:
        raise ValueError(
            "top_n must be between 1 and "
            f"{MAX_EXPLANATION_FEATURES_ALLOWED}."
        )
    return top_n


def _coefficients_for_class(
    classifier: Any, class_index: int, class_count: int
) -> np.ndarray:
    """Return the coefficient row that scores the requested class.

    Multiclass Logistic Regression stores one row per class. Binary Logistic
    Regression stores a single row for the positive class (``classes_[1]``),
    so the negative class uses the negated row.
    """
    coefficients = np.asarray(classifier.coef_)
    if coefficients.ndim != 2:
        raise PipelineInferenceError(
            "Classifier coefficients must be a two-dimensional array."
        )

    if coefficients.shape[0] == class_count:
        return coefficients[class_index]

    if coefficients.shape[0] == 1 and class_count == 2:
        row = coefficients[0]
        return row if class_index == 1 else -row

    raise PipelineInferenceError(
        "Classifier coefficient shape does not match the number of classes."
    )


def _top_feature_contributions(
    pipeline: Any,
    normalized_text: str,
    predicted_label: str,
    top_n: int = MAX_EXPLANATION_FEATURES,
) -> list[dict[str, object]]:
    """Rank positive per-prediction feature contributions for one class."""
    vectorizer = pipeline.named_steps.get("tfidf")
    classifier = pipeline.named_steps.get("classifier")
    if vectorizer is None or classifier is None:
        raise PipelineInferenceError(
            "The pipeline must contain 'tfidf' and 'classifier' steps."
        )
    if not hasattr(classifier, "coef_"):
        raise PipelineInferenceError(
            "The classifier does not expose coefficients for explanations."
        )
    if not hasattr(classifier, "classes_"):
        raise PipelineInferenceError(
            "The classifier does not expose its classes."
        )

    classes = [str(label) for label in classifier.classes_]
    try:
        class_index = classes.index(predicted_label)
    except ValueError as exc:
        raise PipelineInferenceError(
            f"Predicted class {predicted_label!r} is not in classifier classes."
        ) from exc

    coefficient_row = _coefficients_for_class(
        classifier, class_index, len(classes)
    )

    try:
        feature_matrix = vectorizer.transform([normalized_text])
        feature_names = vectorizer.get_feature_names_out()
    except Exception as exc:
        raise PipelineInferenceError(
            f"Could not build explanation features: {exc}"
        ) from exc

    if feature_matrix.shape[0] != 1:
        raise PipelineInferenceError(
            "Expected exactly one feature row for one ticket message."
        )
    if len(feature_names) != len(coefficient_row):
        raise PipelineInferenceError(
            "Vectorizer features and classifier coefficients have different sizes."
        )

    row = feature_matrix.tocsr()[0]
    contributions: list[tuple[str, float]] = []
    for feature_index, feature_value in zip(row.indices, row.data, strict=True):
        contribution = float(feature_value) * float(
            coefficient_row[feature_index]
        )
        if not math.isfinite(contribution) or contribution <= 0.0:
            continue
        rounded = round(contribution, 6)
        if not math.isfinite(rounded) or rounded <= 0.0:
            continue
        contributions.append((str(feature_names[feature_index]), rounded))

    contributions.sort(key=lambda item: item[1], reverse=True)
    return [
        {"token": token, "importance": importance}
        for token, importance in contributions[:top_n]
    ]


def predict_ticket_category_pipeline(
    text: str,
    model_path: Path | None = None,
    top_n: int = MAX_EXPLANATION_FEATURES,
) -> dict[str, object]:
    """Predict a category with the saved pipeline and explain the result."""
    if not isinstance(text, str):
        raise ValueError("Ticket text must be a string.")

    normalized_text = normalize_text(text)
    if not normalized_text:
        raise ValueError("Ticket text must not be blank.")

    top_n = _validate_top_n(top_n)
    pipeline = load_pipeline(model_path)

    try:
        prediction = pipeline.predict([normalized_text])
        probabilities = pipeline.predict_proba([normalized_text])[0]
    except Exception as exc:
        raise PipelineInferenceError(
            f"Could not make a prediction: {exc}"
        ) from exc

    if len(prediction) != 1:
        raise PipelineInferenceError(
            "Expected exactly one prediction for one ticket message."
        )

    classifier = pipeline.named_steps.get("classifier")
    classes = getattr(classifier, "classes_", None)
    if classes is None:
        raise PipelineInferenceError(
            "The loaded pipeline does not expose classifier classes."
        )

    labels = [str(label) for label in classes]
    if len(labels) != len(probabilities):
        raise PipelineInferenceError(
            "Model classes and probability values do not have the same length."
        )

    class_probabilities = {
        label: float(score)
        for label, score in zip(labels, probabilities, strict=True)
    }
    for label, score in class_probabilities.items():
        if not 0.0 <= score <= 1.0:
            raise PipelineInferenceError(
                f"Probability for class {label!r} is outside [0, 1]."
            )
    if abs(sum(class_probabilities.values()) - 1.0) > 1e-6:
        raise PipelineInferenceError("Class probabilities must sum to 1.")

    predicted_category = str(prediction[0])
    confidence = class_probabilities.get(predicted_category)
    if confidence is None:
        raise PipelineInferenceError(
            f"Predicted class {predicted_category!r} is not in classifier classes."
        )

    top_features = _top_feature_contributions(
        pipeline,
        normalized_text,
        predicted_category,
        top_n=top_n,
    )
    review_required = requires_review(confidence)

    return {
        "predicted_category": predicted_category,
        "confidence": confidence,
        "class_probabilities": class_probabilities,
        "manual_review": review_required,
        "review_required": review_required,
        "top_features": top_features,
    }


def get_prediction_explanation(
    text: str,
    model_path: Path | None = None,
    top_n: int = MAX_EXPLANATION_FEATURES,
) -> dict[str, object]:
    """Return the Day 5 explanation payload for one ticket message.

    The explanation uses the actual saved pipeline and the actual predicted
    class. Tokens absent from the TF-IDF vocabulary produce no contribution;
    an empty ``top_features`` list is honest when no active feature has a
    positive contribution.
    """
    result = predict_ticket_category_pipeline(
        text, model_path=model_path, top_n=top_n
    )
    return {
        "predicted_label": result["predicted_category"],
        "confidence": result["confidence"],
        "top_features": result["top_features"],
        "review_required": result["review_required"],
    }
