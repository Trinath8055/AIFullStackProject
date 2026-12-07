"""Inference helpers for the Day 4 TF-IDF + Logistic Regression pipeline.

The module loads the complete pipeline from ``models/model.joblib`` once and
reuses it for every prediction. It never trains a model or downloads anything.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from preprocess import normalize_text

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"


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


def load_pipeline(model_path: Path | None = None) -> Any:
    """Load the saved Day 4 pipeline, raising a clear error if it is missing."""
    resolved_path = MODEL_PATH if model_path is None else Path(model_path)
    if not resolved_path.is_file():
        raise PipelineArtifactsNotFound(
            f"Pipeline model not found: {resolved_path}. "
            "Run `python train.py` first."
        )
    return _load_cached(str(resolved_path.resolve()))


def predict_ticket_category_pipeline(
    text: str, model_path: Path | None = None
) -> dict[str, object]:
    """Predict a ticket category with the saved Day 4 pipeline."""
    if not isinstance(text, str):
        raise ValueError("Ticket text must be a string.")

    normalized_text = normalize_text(text)
    if not normalized_text:
        raise ValueError("Ticket text must not be blank.")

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

    return {
        "predicted_category": predicted_category,
        "confidence": confidence,
        "class_probabilities": class_probabilities,
    }
