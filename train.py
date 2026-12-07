"""Day 4 training pipeline for the VJ Assist AI ticket classifier.

This script trains a scikit-learn Pipeline containing:
1. TF-IDF text vectorization
2. Logistic Regression classification

It reuses the validated Day 3 data preparation and split logic, evaluates the
model on a held-out test set, and saves the complete pipeline to
``models/model.joblib``.

Run from the project root:
    python train.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

from train_model import (
    TARGET_COLUMN,
    TEXT_COLUMN,
    TrainingDataError,
    load_processed_data,
    prepare_training_data,
    split_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    """Create the TF-IDF + Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def train_and_evaluate(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[Pipeline, dict[str, Any]]:
    """Fit the pipeline on training data and evaluate on held-out data."""
    if train_data.empty or test_data.empty:
        raise TrainingDataError("Train and test DataFrames must both contain rows.")

    pipeline = build_pipeline()
    pipeline.fit(train_data[TEXT_COLUMN], train_data[TARGET_COLUMN])

    predictions = pipeline.predict(test_data[TEXT_COLUMN])
    classes = pipeline.named_steps["classifier"].classes_
    labels = [str(label) for label in classes]

    accuracy = float(accuracy_score(test_data[TARGET_COLUMN], predictions))
    macro_f1 = float(
        f1_score(
            test_data[TARGET_COLUMN],
            predictions,
            labels=classes,
            average="macro",
            zero_division=0,
        )
    )
    report_text = classification_report(
        test_data[TARGET_COLUMN],
        predictions,
        labels=classes,
        target_names=labels,
        zero_division=0,
    )
    report_dict = classification_report(
        test_data[TARGET_COLUMN],
        predictions,
        labels=classes,
        target_names=labels,
        zero_division=0,
        output_dict=True,
    )
    confusion = [
        [int(value) for value in row]
        for row in confusion_matrix(
            test_data[TARGET_COLUMN],
            predictions,
            labels=classes,
        ).tolist()
    ]

    return pipeline, {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "report_text": report_text,
        "report_dict": report_dict,
        "confusion": confusion,
        "labels": labels,
    }


def save_pipeline(pipeline: Pipeline, model_path: Path = MODEL_PATH) -> Path:
    """Persist the complete pipeline and verify the file was written."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, model_path)

    if not model_path.is_file() or model_path.stat().st_size == 0:
        raise RuntimeError(f"Model file was not written correctly: {model_path}")

    return model_path


def run_training(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """Run the full Day 4 training workflow and print actual evidence."""
    raw_data = load_processed_data(data_path)
    prepared = prepare_training_data(raw_data)

    print(f"Data source: {Path(data_path).resolve()}")
    print(f"Input rows: {prepared.input_rows}")
    print(f"Dropped rows: {prepared.dropped_rows}")
    print("Mapped class counts:")
    for label, count in prepared.mapped_class_counts.items():
        print(f"  {label}: {count}")
    print(f"Final usable rows: {len(prepared.dataframe)}")

    split = split_dataset(prepared.dataframe)
    print(f"\nTrain rows: {len(split.train)}")
    print(f"Test rows: {len(split.test)}")
    print("Train class distribution:")
    for label, count in split.train[TARGET_COLUMN].value_counts().sort_index().items():
        print(f"  {label}: {count}")
    print("Test class distribution:")
    for label, count in split.test[TARGET_COLUMN].value_counts().sort_index().items():
        print(f"  {label}: {count}")
    if split.singleton_classes:
        print(
            "Singleton classes held in training: "
            f"{', '.join(split.singleton_classes)}"
        )

    pipeline, evaluation = train_and_evaluate(split.train, split.test)

    print("\nPipeline:")
    print(pipeline)

    print(f"\nAccuracy: {evaluation['accuracy']:.4f}")
    print(f"Macro F1: {evaluation['macro_f1']:.4f}")
    print("\nClassification report:")
    print(evaluation["report_text"])
    print("Confusion matrix:")
    print(
        pd.DataFrame(
            evaluation["confusion"],
            index=evaluation["labels"],
            columns=evaluation["labels"],
        ).to_string()
    )

    saved_path = save_pipeline(pipeline, model_path)
    print(f"\nModel saved: {saved_path} ({saved_path.stat().st_size} bytes)")

    sample_text = str(split.train.iloc[0][TEXT_COLUMN])
    reloaded = joblib.load(saved_path)
    probabilities = reloaded.predict_proba([sample_text])[0]
    labels = [str(label) for label in reloaded.named_steps["classifier"].classes_]
    prediction = str(reloaded.predict([sample_text])[0])
    ranked = sorted(zip(labels, probabilities), key=lambda item: item[1], reverse=True)

    print("\nReload check:")
    print(f"  Input: {sample_text!r}")
    print(f"  Prediction: {prediction}")
    print(
        "  Probabilities: "
        + ", ".join(f"{label}={score:.4f}" for label, score in ranked)
    )

    return {
        "accuracy": evaluation["accuracy"],
        "macro_f1": evaluation["macro_f1"],
        "labels": evaluation["labels"],
        "train_rows": len(split.train),
        "test_rows": len(split.test),
        "singleton_classes": list(split.singleton_classes),
        "model_path": str(saved_path),
        "reloaded_prediction": prediction,
    }


def main() -> None:
    """CLI entry point."""
    try:
        run_training()
    except (TrainingDataError, FileNotFoundError) as exc:
        raise SystemExit(f"Training failed: {exc}") from exc


if __name__ == "__main__":
    main()
