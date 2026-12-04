"""Day 2 data pipeline: clean noisy support tickets into ML-ready records.

Run from the project root:
    python preprocess.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw_tickets.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_tickets.csv"

REQUIRED_COLUMNS = [
    "ticket_id",
    "subject",
    "description",
    "priority",
    "channel",
    "category",
]

OUTPUT_COLUMNS = [
    "ticket_id",
    "subject",
    "description",
    "priority",
    "channel",
    "category",
    "model_text",
    "text_length",
    "word_count",
    "has_urgent_words",
]

ALLOWED_PRIORITIES = frozenset({"low", "medium", "high", "critical"})
ALLOWED_CHANNELS = frozenset({"email", "portal", "chat"})
URGENT_PATTERN = r"\b(?:urgent|asap|down|error|failed|issue)\b"
_MISSING_TEXT_VALUES = frozenset({"nan", "none", "nat", "<na>"})


def _is_missing(value: object) -> bool:
    """Return whether a scalar value is null, without treating text as null."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def validate_columns(
    dataframe: pd.DataFrame, source: str | Path = "ticket data"
) -> None:
    """Raise a readable error when any required raw column is absent."""
    missing = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) in {source}: {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV, preserving blank strings and reporting read failures."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw ticket file not found: {path}")

    try:
        dataframe = pd.read_csv(path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Raw ticket file is empty: {path}") from exc
    except (pd.errors.ParserError, OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read raw ticket file {path}: {exc}") from exc

    if dataframe.empty:
        raise ValueError(f"Raw ticket file contains no data rows: {path}")

    validate_columns(dataframe, path)
    return dataframe


def _validate_ticket_ids(dataframe: pd.DataFrame) -> pd.Series:
    """Return stripped IDs after enforcing non-empty, unique values."""
    ids = dataframe["ticket_id"]
    blank_mask = ids.isna() | (ids.astype(str).str.strip() == "")
    if blank_mask.any():
        rows = ", ".join(str(index + 2) for index in dataframe.index[blank_mask])
        raise ValueError(f"Blank or null ticket_id in CSV row(s): {rows}")

    stripped_ids = ids.astype(str).str.strip()
    duplicate_mask = stripped_ids.duplicated(keep=False)
    if duplicate_mask.any():
        duplicates = sorted(stripped_ids[duplicate_mask].unique())
        raise ValueError(f"Duplicate ticket_id values: {', '.join(duplicates)}")

    return stripped_ids


def normalize_text(value: object) -> str:
    """Lowercase, trim, remove punctuation, and collapse whitespace."""
    if _is_missing(value):
        return ""

    text = str(value).strip().lower()
    if not text or text in _MISSING_TEXT_VALUES:
        return ""

    # Replace punctuation and symbols with spaces, then normalize whitespace.
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def _normalize_categorical(
    value: object,
    default: str,
    allowed: frozenset[str] | None = None,
) -> str:
    """Trim/lower a categorical value and apply its default when needed."""
    if _is_missing(value):
        return default

    text = str(value).strip().lower()
    if not text or text in _MISSING_TEXT_VALUES:
        return default
    if allowed is not None and text not in allowed:
        return default
    return text


def clean_and_engineer_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean text, fill invalid categoricals, drop empty rows, add features."""
    validate_columns(dataframe)
    if dataframe.empty:
        raise ValueError("Cannot process an empty ticket DataFrame.")

    data = dataframe.copy()
    data["ticket_id"] = _validate_ticket_ids(data)

    data["subject"] = data["subject"].map(normalize_text)
    data["description"] = data["description"].map(normalize_text)
    data["priority"] = data["priority"].map(
        lambda value: _normalize_categorical(
            value, "medium", ALLOWED_PRIORITIES
        )
    )
    data["channel"] = data["channel"].map(
        lambda value: _normalize_categorical(value, "portal", ALLOWED_CHANNELS)
    )
    data["category"] = data["category"].map(
        lambda value: _normalize_categorical(value, "general")
    )

    both_text_empty = (data["subject"] == "") & (data["description"] == "")
    data = data.loc[~both_text_empty].copy()
    if data.empty:
        raise ValueError(
            "No usable tickets remain after removing rows where subject "
            "and description are both empty."
        )

    data["model_text"] = (
        data["subject"] + " " + data["description"]
    ).str.replace(r"\s+", " ", regex=True).str.strip()
    data["text_length"] = data["model_text"].str.len().astype("int64")
    data["word_count"] = data["model_text"].str.split().str.len().astype("int64")
    data["has_urgent_words"] = (
        data["model_text"]
        .str.contains(URGENT_PATTERN, regex=True, na=False)
        .astype(bool)
    )

    processed = data[OUTPUT_COLUMNS].reset_index(drop=True)
    validate_processed_dataframe(processed)
    return processed


def validate_processed_dataframe(dataframe: pd.DataFrame) -> None:
    """Enforce every output invariant before the CSV is written."""
    if list(dataframe.columns) != OUTPUT_COLUMNS:
        raise ValueError(
            "Processed DataFrame columns are not in the required order. "
            f"Expected {OUTPUT_COLUMNS}, found {list(dataframe.columns)}."
        )
    if dataframe.empty:
        raise ValueError("Processed DataFrame contains no records.")

    ids = dataframe["ticket_id"]
    if ids.isna().any() or (ids.astype(str).str.strip() == "").any():
        raise ValueError("Processed data contains a blank or null ticket_id.")
    if ids.duplicated().any():
        duplicates = sorted(ids[ids.duplicated(keep=False)].unique())
        raise ValueError(f"Processed data contains duplicate ticket_id values: {duplicates}")

    text_columns = ["subject", "description", "priority", "channel", "category"]
    for column in text_columns:
        values = dataframe[column]
        if values.isna().any():
            raise ValueError(f"Processed column '{column}' contains null values.")

    for column in ["priority", "channel", "category"]:
        if (dataframe[column].astype(str).str.strip() == "").any():
            raise ValueError(f"Processed column '{column}' contains blank values.")

    model_text = dataframe["model_text"]
    if model_text.isna().any() or (model_text.astype(str).str.strip() == "").any():
        raise ValueError("Processed data contains an empty model_text value.")

    feature_columns = ["text_length", "word_count", "has_urgent_words"]
    if dataframe[feature_columns].isna().any().any():
        raise ValueError("Processed data contains null derived features.")
    if not pd.api.types.is_integer_dtype(dataframe["text_length"]):
        raise ValueError("text_length must use an integer dtype.")
    if not pd.api.types.is_integer_dtype(dataframe["word_count"]):
        raise ValueError("word_count must use an integer dtype.")
    if not pd.api.types.is_bool_dtype(dataframe["has_urgent_words"]):
        raise ValueError("has_urgent_words must use a boolean dtype.")

    invalid_priorities = sorted(set(dataframe["priority"]) - ALLOWED_PRIORITIES)
    if invalid_priorities:
        raise ValueError(f"Invalid priority values: {invalid_priorities}")

    invalid_channels = sorted(set(dataframe["channel"]) - ALLOWED_CHANNELS)
    if invalid_channels:
        raise ValueError(f"Invalid channel values: {invalid_channels}")

    expected_lengths = model_text.astype(str).str.len()
    if not (dataframe["text_length"] == expected_lengths).all():
        raise ValueError("text_length does not match the final model_text.")

    expected_word_counts = model_text.astype(str).str.split().str.len()
    if not (dataframe["word_count"] == expected_word_counts).all():
        raise ValueError("word_count does not match the final model_text.")

    expected_urgent = model_text.astype(str).str.contains(
        URGENT_PATTERN, regex=True, na=False
    )
    if not (dataframe["has_urgent_words"].astype(bool) == expected_urgent).all():
        raise ValueError("has_urgent_words does not match the whole-word rule.")


def preprocess_file(
    input_path: Path = RAW_DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Run the full pipeline, validate the output, and write the processed CSV."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    raw_data = load_raw_data(input_path)
    input_count = len(raw_data)

    processed = clean_and_engineer_features(raw_data)
    validate_processed_dataframe(processed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False)

    dropped_count = input_count - len(processed)
    print(f"Input rows: {input_count}")
    print(f"Dropped rows (both subject and description empty): {dropped_count}")
    print(f"Output rows: {len(processed)}")
    print(f"Output path: {output_path.resolve()}")
    return processed


if __name__ == "__main__":
    preprocess_file()
