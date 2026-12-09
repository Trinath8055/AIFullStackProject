"""Compare recorded Day 4 training runs by held-out macro F1.

Usage:
    python compare_runs.py
    python compare_runs.py --experiments reports/experiments.json
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from reporting import EXPERIMENTS_FILENAME, REPORTS_DIR, load_experiments


def _format_metric(value: object) -> str:
    """Format a finite numeric metric, or return n/a for anything else."""
    if value is None or isinstance(value, bool):
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.4f}"


def rank_runs(experiments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return runs ordered by macro F1, highest first."""
    if len(experiments) < 2:
        raise ValueError(
            "At least two experiment runs are required to compare. "
            "Run `python train.py` again to record another run."
        )

    for run in experiments:
        if "run_id" not in run or "macro_f1" not in run:
            raise ValueError(
                "Every experiment run must include run_id and macro_f1."
            )
        try:
            score = float(run["macro_f1"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Run {run['run_id']!r} has a non-numeric macro_f1."
            ) from exc
        if isinstance(run["macro_f1"], bool) or not math.isfinite(score):
            raise ValueError(
                f"Run {run['run_id']!r} has a non-numeric or non-finite macro_f1."
            )

    return sorted(
        experiments,
        key=lambda run: (-float(run["macro_f1"]), str(run["run_id"])),
    )


def format_comparison(experiments: list[dict[str, Any]]) -> str:
    """Build a plain-text comparison table and summary."""
    ranked = rank_runs(experiments)
    lines = [
        "Rank  Macro F1  Accuracy  Run ID                          Model",
        "----  --------  --------  ------------------------------  -------------------------",
    ]
    for rank, run in enumerate(ranked, start=1):
        accuracy_text = _format_metric(run.get("accuracy"))
        lines.append(
            f"{rank:<4}  {float(run['macro_f1']):.4f}    {accuracy_text:<8}  "
            f"{str(run['run_id']):<30}  {str(run.get('model', 'n/a'))}"
        )

    best = ranked[0]
    worst = ranked[-1]
    delta = float(best["macro_f1"]) - float(worst["macro_f1"])
    lines.extend(
        [
            "",
            f"Best macro F1: {float(best['macro_f1']):.4f} ({best['run_id']})",
            f"Worst macro F1: {float(worst['macro_f1']):.4f} ({worst['run_id']})",
            f"Best - worst delta: {delta:.4f}",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Compare Day 4 experiment runs by macro F1."
    )
    parser.add_argument(
        "--experiments",
        type=Path,
        default=REPORTS_DIR / EXPERIMENTS_FILENAME,
        help="Path to experiments.json (default: reports/experiments.json).",
    )
    args = parser.parse_args(argv)

    try:
        experiments = load_experiments(args.experiments)
        comparison = format_comparison(experiments)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Comparison failed: {exc}") from exc

    print(f"Experiments: {args.experiments}")
    print(comparison)


if __name__ == "__main__":
    main()
