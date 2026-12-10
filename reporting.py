"""Report generation and append-only experiment tracking for Day 4 runs.

The training CLI writes three files under ``reports/``:

- ``metrics_latest.json``: the complete metrics for the newest run;
- ``confusion_matrix.csv``: the newest run's labeled confusion matrix;
- ``experiments.json``: an append-only JSON array of every recorded run.

Existing experiment entries are never edited or removed. A duplicate
``run_id`` is rejected so an accidental retry cannot silently replace history.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import config

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = config.REPORTS_DIR
METRICS_LATEST_FILENAME = "metrics_latest.json"
CONFUSION_MATRIX_FILENAME = "confusion_matrix.csv"
EXPERIMENTS_FILENAME = "experiments.json"


def _write_text_atomic(path: Path, text: str) -> Path:
    """Write text through a temporary file, then replace the destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(text, encoding="utf-8")
    os.replace(temporary_path, path)
    return path


def write_metrics_latest(
    record: dict[str, Any],
    path: Path = REPORTS_DIR / METRICS_LATEST_FILENAME,
) -> Path:
    """Write the latest run's metrics as formatted JSON."""
    if not isinstance(record, dict):
        raise ValueError("Metrics record must be a dictionary.")
    return _write_text_atomic(path, json.dumps(record, indent=2) + "\n")


def write_confusion_matrix_csv(
    labels: list[str],
    matrix: list[list[int]],
    path: Path = REPORTS_DIR / CONFUSION_MATRIX_FILENAME,
) -> Path:
    """Write a labeled confusion matrix CSV with one row and column per class."""
    if not labels:
        raise ValueError("Confusion matrix labels must not be empty.")
    if len(matrix) != len(labels) or any(
        len(row) != len(labels) for row in matrix
    ):
        raise ValueError(
            "Confusion matrix must be square and match the number of labels."
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([""] + list(labels))
        for label, row in zip(labels, matrix, strict=True):
            writer.writerow([label] + list(row))
    return path


def load_experiments(
    path: Path = REPORTS_DIR / EXPERIMENTS_FILENAME,
) -> list[dict[str, Any]]:
    """Load the experiment history, failing clearly on malformed input."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Experiment history not found: {path}. Run `python train.py` first."
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Experiment history is not valid JSON: {path}: {exc}"
        ) from exc

    if not isinstance(data, list):
        raise ValueError(
            f"Experiment history must contain a JSON array of runs: {path}"
        )
    if not all(isinstance(item, dict) for item in data):
        raise ValueError(
            f"Every experiment history entry must be a JSON object: {path}"
        )
    return data


def append_experiment(
    record: dict[str, Any],
    path: Path = REPORTS_DIR / EXPERIMENTS_FILENAME,
) -> Path:
    """Append one run to the history, preserving every existing entry."""
    if not isinstance(record, dict):
        raise ValueError("Experiment record must be a dictionary.")
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Experiment record must include a non-empty run_id.")

    path = Path(path)
    existing = load_experiments(path) if path.is_file() else []
    if any(item.get("run_id") == run_id for item in existing):
        raise ValueError(f"Experiment run_id already exists: {run_id}")

    existing.append(record)
    return _write_text_atomic(path, json.dumps(existing, indent=2) + "\n")


def write_reports(
    record: dict[str, Any],
    reports_dir: Path = REPORTS_DIR,
) -> tuple[Path, Path, Path]:
    """Write latest metrics, latest confusion matrix, and append history."""
    reports_dir = Path(reports_dir)
    metrics_path = write_metrics_latest(
        record, reports_dir / METRICS_LATEST_FILENAME
    )
    confusion_path = write_confusion_matrix_csv(
        list(record["labels"]),
        [list(row) for row in record["confusion_matrix"]],
        reports_dir / CONFUSION_MATRIX_FILENAME,
    )
    experiments_path = append_experiment(
        record, reports_dir / EXPERIMENTS_FILENAME
    )
    return metrics_path, confusion_path, experiments_path
