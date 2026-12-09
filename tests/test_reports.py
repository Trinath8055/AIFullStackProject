"""Tests for Day 4 metrics reports and append-only experiment history."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import reporting
import train as day4_training


def make_record(run_id: str = "run-1") -> dict[str, object]:
    """Return a small valid experiment record."""
    return {
        "run_id": run_id,
        "timestamp_utc": "2026-12-07T00:00:00+00:00",
        "model": "test_model",
        "accuracy": 0.5,
        "macro_f1": 0.4,
        "labels": ["Account", "Technical"],
        "confusion_matrix": [[1, 0], [0, 1]],
        "classification_report": {"accuracy": 0.5},
    }


def test_write_metrics_latest_creates_json(tmp_path: Path) -> None:
    record = make_record()
    path = tmp_path / "metrics_latest.json"

    written = reporting.write_metrics_latest(record, path)

    assert written == path
    assert json.loads(path.read_text(encoding="utf-8")) == record


def test_write_confusion_matrix_csv_writes_labels(tmp_path: Path) -> None:
    path = reporting.write_confusion_matrix_csv(
        ["Account", "Billing", "General", "Technical"],
        [
            [1, 0, 0, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 5],
        ],
        tmp_path / "confusion_matrix.csv",
    )

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == ",Account,Billing,General,Technical"
    assert lines[1] == "Account,1,0,0,1"
    assert lines[2] == "Billing,0,0,0,1"
    assert lines[3] == "General,0,0,0,0"
    assert lines[4] == "Technical,0,0,0,5"
    assert len(lines) == 5


def test_confusion_matrix_rejects_mismatched_shape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="square"):
        reporting.write_confusion_matrix_csv(
            ["Account", "Technical"],
            [[1, 0, 0], [0, 1, 0]],
            tmp_path / "bad.csv",
        )


def test_append_experiment_preserves_existing_runs(tmp_path: Path) -> None:
    path = tmp_path / "experiments.json"

    reporting.append_experiment(make_record("run-1"), path)
    reporting.append_experiment(make_record("run-2"), path)

    experiments = json.loads(path.read_text(encoding="utf-8"))
    assert [run["run_id"] for run in experiments] == ["run-1", "run-2"]
    assert experiments[0] == make_record("run-1")


def test_append_experiment_rejects_duplicate_run_id(tmp_path: Path) -> None:
    path = tmp_path / "experiments.json"
    reporting.append_experiment(make_record("run-1"), path)

    with pytest.raises(ValueError, match="already exists"):
        reporting.append_experiment(make_record("run-1"), path)

    assert len(reporting.load_experiments(path)) == 1


def test_load_experiments_reports_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "experiments.json"
    path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON"):
        reporting.load_experiments(path)


def test_load_experiments_requires_a_list(tmp_path: Path) -> None:
    path = tmp_path / "experiments.json"
    path.write_text(json.dumps({"run_id": "run-1"}), encoding="utf-8")

    with pytest.raises(ValueError, match="JSON array"):
        reporting.load_experiments(path)


def test_run_training_writes_all_reports(
    training_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "processed.csv"
    training_dataframe.to_csv(data_path, index=False)
    reports_dir = tmp_path / "reports"

    first = day4_training.run_training(
        data_path=data_path,
        model_path=tmp_path / "model.joblib",
        reports_dir=reports_dir,
        run_id="run-test-1",
    )
    second = day4_training.run_training(
        data_path=data_path,
        model_path=tmp_path / "model.joblib",
        reports_dir=reports_dir,
        run_id="run-test-2",
    )

    metrics_path = reports_dir / reporting.METRICS_LATEST_FILENAME
    confusion_path = reports_dir / reporting.CONFUSION_MATRIX_FILENAME
    experiments_path = reports_dir / reporting.EXPERIMENTS_FILENAME
    assert metrics_path.is_file()
    assert confusion_path.is_file()
    assert experiments_path.is_file()
    assert first["run_id"] == "run-test-1"
    assert second["run_id"] == "run-test-2"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["run_id"] == "run-test-2"
    assert metrics["manual_review_threshold"] == 0.60
    assert set(metrics["labels"]) == {
        "Account",
        "Billing",
        "General",
        "Technical",
    }
    assert len(metrics["confusion_matrix"]) == len(metrics["labels"])
    assert all(
        len(row) == len(metrics["labels"])
        for row in metrics["confusion_matrix"]
    )

    experiments = json.loads(experiments_path.read_text(encoding="utf-8"))
    assert [run["run_id"] for run in experiments] == [
        "run-test-1",
        "run-test-2",
    ]

    lines = confusion_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(metrics["labels"]) + 1
    assert lines[0].startswith(",")
