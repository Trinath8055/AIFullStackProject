"""Tests for the Day 4 run comparison CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import compare_runs


def make_run(
    run_id: str,
    macro_f1: float,
    accuracy: object = 0.5,
) -> dict[str, object]:
    """Return a minimal experiment run record."""
    return {
        "run_id": run_id,
        "model": "test_model",
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


def test_rank_runs_orders_by_macro_f1_descending() -> None:
    ranked = compare_runs.rank_runs(
        [
            make_run("run-low", 0.20),
            make_run("run-high", 0.80),
            make_run("run-mid", 0.50),
        ]
    )

    assert [run["run_id"] for run in ranked] == [
        "run-high",
        "run-mid",
        "run-low",
    ]


def test_rank_runs_requires_at_least_two_runs() -> None:
    with pytest.raises(ValueError, match="At least two"):
        compare_runs.rank_runs([make_run("run-only", 0.50)])


def test_rank_runs_rejects_missing_metric() -> None:
    with pytest.raises(ValueError, match="macro_f1"):
        compare_runs.rank_runs(
            [
                make_run("run-1", 0.50),
                {"run_id": "run-2", "accuracy": 0.50},
            ]
        )

    with pytest.raises(ValueError, match="macro_f1"):
        compare_runs.rank_runs(
            [make_run("run-1", 0.50), make_run("run-2", float("nan"))]
        )


def test_format_comparison_includes_table_and_delta() -> None:
    output = compare_runs.format_comparison(
        [
            make_run("run-a", 0.25, accuracy="0.6000"),
            make_run("run-b", 0.75, accuracy=0.90),
            make_run("run-c", 0.50, accuracy=float("nan")),
            make_run("run-d", 0.40, accuracy=True),
        ]
    )

    assert "Rank" in output
    assert "run-b" in output
    assert "0.7500" in output
    assert "0.6000" in output
    assert output.count("n/a") >= 2
    assert "1.0000" not in output
    assert "Best macro F1: 0.7500 (run-b)" in output
    assert "Worst macro F1: 0.2500 (run-a)" in output
    assert "Best - worst delta: 0.5000" in output


def test_cli_reads_experiments_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "experiments.json"
    path.write_text(
        json.dumps(
            [
                make_run("run-a", 0.25, accuracy=0.60),
                make_run("run-b", 0.75, accuracy=0.90),
            ]
        ),
        encoding="utf-8",
    )

    compare_runs.main(["--experiments", str(path)])

    output = capsys.readouterr().out
    assert f"Experiments: {path}" in output
    assert "Best macro F1: 0.7500 (run-b)" in output


def test_cli_missing_file_exits_cleanly(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"

    with pytest.raises(SystemExit, match="Comparison failed"):
        compare_runs.main(["--experiments", str(missing)])


def test_cli_with_one_run_exits_cleanly(
    tmp_path: Path,
) -> None:
    path = tmp_path / "experiments.json"
    path.write_text(json.dumps([make_run("run-only", 0.5)]), encoding="utf-8")

    with pytest.raises(SystemExit, match="At least two"):
        compare_runs.main(["--experiments", str(path)])
