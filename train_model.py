"""Day 3 training pipeline for the VJ Assist AI ticket category classifier.

Run from the project root:
    python train_model.py
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from models.predict import (
    MODEL_FILENAME,
    VECTORIZER_FILENAME,
    clear_model_cache,
    predict_ticket_category,
)
from preprocess import normalize_text

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
TEXT_COLUMN = "model_text"
CATEGORY_COLUMN = "category"
TARGET_COLUMN = "target_category"
RANDOM_STATE = 42
TEST_SIZE = 0.25
MIN_CLASS_SAMPLES_FOR_STRATIFY = 2
NB_ALPHA = 0.1
NB_FIT_PRIOR = False
_MISSING_VALUES = frozenset({"", "nan", "none", "nat", "<na>"})

CATEGORY_MAPPING: dict[str, str] = {
    "billing": "Billing",
    "authentication": "Account",
    "permissions": "Account",
    "account": "Account",
    "integration": "Technical",
    "deployment": "Technical",
    "performance": "Technical",
    "data": "Technical",
    "notifications": "Technical",
    "ui": "Technical",
    "technical": "Technical",
    "general": "General",
    "other": "General",
}


class TrainingDataError(ValueError):
    """Raised when the processed data cannot be used for training."""


@dataclass(frozen=True)
class PreparedData:
    """Validated and mapped training data plus audit counts."""

    dataframe: pd.DataFrame
    input_rows: int
    dropped_rows: int
    original_category_counts: dict[str, int]
    mapped_class_counts: dict[str, int]


@dataclass(frozen=True)
class SplitResult:
    """Deterministic train/test split with any singleton classes noted."""

    train: pd.DataFrame
    test: pd.DataFrame
    singleton_classes: tuple[str, ...]


@dataclass(frozen=True)
class Evaluation:
    """Held-out evaluation results."""

    accuracy: float
    macro_f1: float
    report_text: str
    report_dict: dict[str, Any]
    confusion: list[list[int]]
    labels: list[str]


def _as_text_series(dataframe: pd.DataFrame) -> pd.Series:
    """Return normalized text, using subject/description as a fallback."""
    if TEXT_COLUMN in dataframe.columns:
        values = dataframe[TEXT_COLUMN]
    elif {"subject", "description"}.issubset(dataframe.columns):
        values = (
            dataframe["subject"].fillna("").astype(str)
            + " "
            + dataframe["description"].fillna("").astype(str)
        )
    else:
        raise TrainingDataError(
            "Missing required text column 'model_text' (or both "
            "'subject' and 'description')."
        )

    return values.fillna("").astype(str).map(normalize_text)


def _as_category_series(dataframe: pd.DataFrame) -> pd.Series:
    """Return stripped, lowercased category values with blanks as empty."""
    if CATEGORY_COLUMN not in dataframe.columns:
        raise TrainingDataError("Missing required category column 'category'.")

    values = dataframe[CATEGORY_COLUMN]
    values = values.where(values.notna(), "").astype(str).str.strip().str.lower()
    return values.where(~values.isin(_MISSING_VALUES), "")


def map_categories(categories: pd.Series) -> pd.Series:
    """Map detailed Day 2 categories to the four Day 3 target classes."""
    normalized = (
        categories.where(categories.notna(), "")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    normalized = normalized.where(~normalized.isin(_MISSING_VALUES), "")

    blank = normalized == ""
    if blank.any():
        raise TrainingDataError("Category labels must not be blank or null.")

    mapped = normalized.map(CATEGORY_MAPPING)
    unknown = sorted(normalized[mapped.isna()].unique())
    if unknown:
        raise TrainingDataError(
            "Unknown category label(s): "
            f"{', '.join(unknown)}. Update CATEGORY_MAPPING in train_model.py."
        )

    return mapped.rename(TARGET_COLUMN)


def load_processed_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Day 2 processed CSV and report unreadable input clearly."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Processed training data not found: {path}. Run preprocess.py first."
        )

    try:
        dataframe = pd.read_csv(path, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise TrainingDataError(
            f"Processed training data is empty (no header): {path}"
        ) from exc
    except (pd.errors.ParserError, OSError, UnicodeDecodeError) as exc:
        raise TrainingDataError(
            f"Could not read processed training data {path}: {exc}"
        ) from exc

    if dataframe.empty:
        raise TrainingDataError(f"Processed training data has no rows: {path}")
    return dataframe


def prepare_training_data(dataframe: pd.DataFrame) -> PreparedData:
    """Validate text/category fields, drop unusable rows, and map labels."""
    if dataframe.empty:
        raise TrainingDataError("Cannot prepare an empty training DataFrame.")

    data = dataframe.reset_index(drop=True)
    input_rows = len(data)
    text_values = _as_text_series(data)
    category_values = _as_category_series(data)

    original_counts = {
        str(label): int(count)
        for label, count in category_values[
            category_values != ""
        ].value_counts().sort_index().items()
    }

    # Validate every non-blank source label, including rows that may later be
    # dropped for blank text, so unknown labels are never silently ignored.
    non_blank_categories = category_values[category_values != ""]
    mapped_all = map_categories(non_blank_categories)

    usable_mask = (text_values != "") & (category_values != "")
    dropped_rows = int((~usable_mask).sum())
    if not usable_mask.any():
        raise TrainingDataError(
            "No usable training rows remain after removing blank text and labels."
        )

    prepared = pd.DataFrame(
        {
            TEXT_COLUMN: text_values[usable_mask],
            CATEGORY_COLUMN: category_values[usable_mask],
            TARGET_COLUMN: mapped_all.reindex(text_values.index)[usable_mask],
        }
    ).reset_index(drop=True)

    if prepared[TARGET_COLUMN].nunique() < 2:
        raise TrainingDataError(
            "Training data must contain at least two target classes after "
            "mapping. Found: "
            f"{sorted(prepared[TARGET_COLUMN].unique())}"
        )

    mapped_counts = {
        str(label): int(count)
        for label, count in prepared[TARGET_COLUMN].value_counts().sort_index().items()
    }

    return PreparedData(
        dataframe=prepared,
        input_rows=input_rows,
        dropped_rows=dropped_rows,
        original_category_counts=original_counts,
        mapped_class_counts=mapped_counts,
    )


def split_dataset(
    dataframe: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> SplitResult:
    """Split deterministically, holding singleton classes in training.

    Stratification is used when every class has at least two samples. Classes
    with one sample cannot be stratified safely, so they are held in the
    training set and the remaining classes are split with stratification.
    """
    required = {TEXT_COLUMN, TARGET_COLUMN}
    missing = required - set(dataframe.columns)
    if missing:
        raise TrainingDataError(
            f"Cannot split data; missing column(s): {', '.join(sorted(missing))}."
        )
    if dataframe.empty:
        raise TrainingDataError("Cannot split an empty training DataFrame.")
    if not 0.0 < test_size < 1.0:
        raise TrainingDataError(
            f"test_size must be between 0 and 1, found {test_size!r}."
        )

    counts = dataframe[TARGET_COLUMN].value_counts()
    singleton_classes = tuple(
        sorted(
            str(label)
            for label, count in counts.items()
            if count < MIN_CLASS_SAMPLES_FOR_STRATIFY
        )
    )

    singleton_mask = dataframe[TARGET_COLUMN].isin(singleton_classes)
    singleton_rows = dataframe.loc[singleton_mask].copy()
    splittable = dataframe.loc[~singleton_mask].copy()

    if splittable.empty or splittable[TARGET_COLUMN].nunique() < 2:
        raise TrainingDataError(
            "Not enough non-singleton samples to create a train/test split "
            "with at least two classes."
        )

    n_test = max(1, ceil(len(splittable) * test_size))
    n_classes = int(splittable[TARGET_COLUMN].nunique())
    if n_test < n_classes:
        raise TrainingDataError(
            "The requested test split is too small to include every class. "
            f"Need at least {n_classes} test rows, got {n_test}."
        )

    train_main, test_data = train_test_split(
        splittable,
        test_size=test_size,
        random_state=random_state,
        stratify=splittable[TARGET_COLUMN],
    )
    train_data = pd.concat([train_main, singleton_rows], axis=0).sort_index()
    test_data = test_data.sort_index()

    if train_data[TARGET_COLUMN].nunique() < 2:
        raise TrainingDataError(
            "The training split contains fewer than two target classes."
        )
    if test_data[TARGET_COLUMN].nunique() < 2:
        raise TrainingDataError(
            "The test split contains fewer than two target classes; "
            "collect more data or adjust the split."
        )

    return SplitResult(
        train=train_data,
        test=test_data,
        singleton_classes=singleton_classes,
    )


def build_vectorizer() -> TfidfVectorizer:
    """Create the deterministic TF-IDF vectorizer used by the baseline."""
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
    )


def train_and_evaluate(
    train_data: pd.DataFrame, test_data: pd.DataFrame
) -> tuple[MultinomialNB, TfidfVectorizer, Evaluation]:
    """Fit the vectorizer on training text only, then train and evaluate."""
    if train_data.empty or test_data.empty:
        raise TrainingDataError("Train and test DataFrames must both contain rows.")

    vectorizer = build_vectorizer()
    train_features = vectorizer.fit_transform(train_data[TEXT_COLUMN])

    # The dataset is tiny and imbalanced (21 Technical rows vs 1 General row).
    # With learned class priors, the baseline predicted Technical for every
    # held-out row. A uniform prior and lighter smoothing keep this baseline
    # usable for the demo without changing the required algorithm.
    model = MultinomialNB(alpha=NB_ALPHA, fit_prior=NB_FIT_PRIOR)
    model.fit(train_features, train_data[TARGET_COLUMN])

    test_features = vectorizer.transform(test_data[TEXT_COLUMN])
    predictions = model.predict(test_features)
    labels = [str(label) for label in model.classes_]

    accuracy = float(accuracy_score(test_data[TARGET_COLUMN], predictions))
    macro_f1 = float(
        f1_score(
            test_data[TARGET_COLUMN],
            predictions,
            labels=model.classes_,
            average="macro",
            zero_division=0,
        )
    )
    report_text = classification_report(
        test_data[TARGET_COLUMN],
        predictions,
        labels=model.classes_,
        target_names=labels,
        zero_division=0,
    )
    report_dict = classification_report(
        test_data[TARGET_COLUMN],
        predictions,
        labels=model.classes_,
        target_names=labels,
        zero_division=0,
        output_dict=True,
    )
    confusion = [
        [int(value) for value in row]
        for row in confusion_matrix(
            test_data[TARGET_COLUMN], predictions, labels=model.classes_
        ).tolist()
    ]

    return model, vectorizer, Evaluation(
        accuracy=accuracy,
        macro_f1=macro_f1,
        report_text=report_text,
        report_dict=report_dict,
        confusion=confusion,
        labels=labels,
    )


def save_artifacts(
    model: MultinomialNB,
    vectorizer: TfidfVectorizer,
    artifact_dir: Path = ARTIFACT_DIR,
) -> tuple[Path, Path]:
    """Persist both fitted objects and verify non-empty files were written."""
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifact_dir / MODEL_FILENAME
    vectorizer_path = artifact_dir / VECTORIZER_FILENAME
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    for path in (model_path, vectorizer_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Artifact was not written correctly: {path}")

    # A later in-process reload must not reuse a previously cached model.
    clear_model_cache()
    return model_path, vectorizer_path


def run_training(
    data_path: Path = DATA_PATH,
    artifact_dir: Path = ARTIFACT_DIR,
) -> dict[str, Any]:
    """Run the full Day 3 pipeline and print actual training evidence."""
    raw_data = load_processed_data(data_path)
    prepared = prepare_training_data(raw_data)

    print(f"Data source: {Path(data_path).resolve()}")
    print(f"Input rows: {prepared.input_rows}")
    print(
        "Dropped rows (blank text or blank category): "
        f"{prepared.dropped_rows}"
    )
    print("Original category counts:")
    for label, count in prepared.original_category_counts.items():
        print(f"  {label}: {count}")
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

    print(f"\nVectorizer: {build_vectorizer()}")
    print(
        "Model: MultinomialNB("
        f"alpha={NB_ALPHA}, fit_prior={NB_FIT_PRIOR})"
    )
    print(f"Random state: {RANDOM_STATE}")
    print(f"Test size: {TEST_SIZE}")

    model, vectorizer, evaluation = train_and_evaluate(split.train, split.test)

    print(f"\nAccuracy: {evaluation.accuracy:.4f}")
    print(f"Macro F1: {evaluation.macro_f1:.4f}")
    print("\nClassification report:")
    print(evaluation.report_text)
    print("Confusion matrix:")
    print(
        pd.DataFrame(
            evaluation.confusion,
            index=evaluation.labels,
            columns=evaluation.labels,
        ).to_string()
    )

    model_path, vectorizer_path = save_artifacts(model, vectorizer, artifact_dir)
    print("\nArtifacts saved:")
    for path in (model_path, vectorizer_path):
        print(f"  {path} ({path.stat().st_size} bytes)")

    sample_text = str(split.train.iloc[0][TEXT_COLUMN])
    reloaded_prediction = predict_ticket_category(
        sample_text, artifact_dir=artifact_dir
    )
    print(f"\nReload check on: {sample_text!r}")
    print(f"Reloaded prediction: {reloaded_prediction}")

    return {
        "accuracy": evaluation.accuracy,
        "macro_f1": evaluation.macro_f1,
        "labels": evaluation.labels,
        "input_rows": prepared.input_rows,
        "dropped_rows": prepared.dropped_rows,
        "original_category_counts": prepared.original_category_counts,
        "mapped_class_counts": prepared.mapped_class_counts,
        "train_rows": len(split.train),
        "test_rows": len(split.test),
        "singleton_classes": list(split.singleton_classes),
        "model_path": str(model_path),
        "vectorizer_path": str(vectorizer_path),
        "reloaded_prediction": reloaded_prediction,
    }


def main() -> None:
    """CLI entry point."""
    try:
        run_training()
    except (TrainingDataError, FileNotFoundError) as exc:
        raise SystemExit(f"Training failed: {exc}") from exc


if __name__ == "__main__":
    main()
