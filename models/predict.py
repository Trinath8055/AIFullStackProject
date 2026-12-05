"""Reusable inference helpers for the Day 3 ticket category model.

The module loads the trained TF-IDF vectorizer and classifier from local
joblib artifacts. It never trains a model or downloads anything.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from preprocess import normalize_text

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_FILENAME = "trained_model.pkl"
VECTORIZER_FILENAME = "vectorizer.pkl"


class ModelArtifactsNotFound(FileNotFoundError):
    """Raised when the trained model or vectorizer file is missing."""


class ModelInferenceError(RuntimeError):
    """Raised when a loaded artifact cannot be used for inference."""


@lru_cache(maxsize=4)
def _load_cached(
    model_path: str, vectorizer_path: str
) -> tuple[Any, Any]:
    """Load and validate artifacts once per resolved path pair."""
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
    except Exception as exc:
        raise ModelInferenceError(
            f"Could not load model artifacts from {model_path} and "
            f"{vectorizer_path}: {exc}"
        ) from exc

    if not hasattr(model, "predict"):
        raise ModelInferenceError(
            f"Loaded model at {model_path} does not provide predict()."
        )
    if not hasattr(vectorizer, "transform"):
        raise ModelInferenceError(
            f"Loaded vectorizer at {vectorizer_path} does not provide transform()."
        )
    return model, vectorizer


def clear_model_cache() -> None:
    """Clear cached artifacts so retrained files are loaded on the next call."""
    _load_cached.cache_clear()


def load_model_artifacts(
    artifact_dir: Path | None = None,
) -> tuple[Any, Any]:
    """Load the trained model and vectorizer from local artifact files.

    Raises:
        ModelArtifactsNotFound: if either artifact file is missing.
        ModelInferenceError: if an artifact cannot be loaded or is invalid.
    """
    resolved_dir = ARTIFACT_DIR if artifact_dir is None else Path(artifact_dir)
    model_path = resolved_dir / MODEL_FILENAME
    vectorizer_path = resolved_dir / VECTORIZER_FILENAME

    missing = [
        str(path)
        for path in (model_path, vectorizer_path)
        if not path.is_file()
    ]
    if missing:
        raise ModelArtifactsNotFound(
            "Model artifacts not found: "
            f"{', '.join(missing)}. Run `python train_model.py` first."
        )

    return _load_cached(str(model_path.resolve()), str(vectorizer_path.resolve()))


def predict_ticket_category(
    text: str, artifact_dir: Path | None = None
) -> dict[str, object]:
    """Predict a broad support category for one ticket message.

    The input is normalized with the same Day 2 text rules used during
    training. The returned confidence is the model's probability for the
    predicted class; for Naive Bayes this is a confidence-like score, not a
    calibrated probability.
    """
    if not isinstance(text, str):
        raise ValueError("Ticket text must be a string.")

    normalized_text = normalize_text(text)
    if not normalized_text:
        raise ValueError("Ticket text must not be blank.")

    model, vectorizer = load_model_artifacts(artifact_dir)

    try:
        features = vectorizer.transform([normalized_text])
        prediction = model.predict(features)
    except Exception as exc:
        raise ModelInferenceError(f"Could not make a prediction: {exc}") from exc

    if len(prediction) != 1:
        raise ModelInferenceError(
            "Expected exactly one prediction for one ticket message."
        )

    predicted_category = str(prediction[0])
    confidence: float | None = None
    class_probabilities: dict[str, float] | None = None

    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(features)[0]
        except Exception as exc:
            raise ModelInferenceError(
                f"Could not calculate prediction probabilities: {exc}"
            ) from exc

        classes = [str(label) for label in model.classes_]
        if len(classes) != len(probabilities):
            raise ModelInferenceError(
                "Model classes and probability values do not have the same length."
            )

        class_probabilities = {
            label: float(score)
            for label, score in zip(classes, probabilities, strict=True)
        }
        for label, score in class_probabilities.items():
            if not 0.0 <= score <= 1.0:
                raise ModelInferenceError(
                    f"Probability for class {label!r} is outside [0, 1]."
                )

        confidence = class_probabilities.get(predicted_category)
        if confidence is None:
            raise ModelInferenceError(
                f"Predicted class {predicted_category!r} is not in model.classes_."
            )

    return {
        "predicted_category": predicted_category,
        "confidence": confidence,
        "class_probabilities": class_probabilities,
    }
