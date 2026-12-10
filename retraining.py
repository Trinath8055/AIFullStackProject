"""Controlled retraining for Day 6.

Only human-approved records with an explicit corrected label are merged into the
original training rows. The Day 4 holdout split is recreated with the same
random seed and is never changed by feedback, which keeps the old-vs-new
comparison fair and prevents holdout leakage.

A retrained model is saved as a new artifact and registered as inactive. The
existing active model is never overwritten or activated automatically.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

import config
import model_evaluation
import model_registry
import review_queue
import train
from preprocess import normalize_text
from train_model import (
    CATEGORY_COLUMN,
    TARGET_COLUMN,
    TEXT_COLUMN,
    TrainingDataError,
    load_processed_data,
    prepare_training_data,
    split_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = config.TRAINING_DATA_PATH
QUEUE_PATH = review_queue.QUEUE_PATH
REGISTRY_PATH = model_registry.REGISTRY_PATH
MODELS_DIR = config.MODEL_ARTIFACT_PATH.parent
REPORTS_DIR = config.REPORTS_DIR
RANDOM_STATE = 42


class RetrainingError(RuntimeError):
    """Raised when controlled retraining cannot complete safely."""


def _resolve_path(path: Path | None, default: Path) -> Path:
    return default if path is None else Path(path)


def _metric_payload(metrics: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-safe metrics including per-class values."""
    summary = model_evaluation.metric_summary(metrics)
    summary["per_class"] = metrics["per_class"]
    summary["confusion_matrix"] = metrics["confusion_matrix"]
    return summary


def _build_feedback_rows(
    approved: list[dict[str, Any]],
    train_texts: set[str],
    holdout_texts: set[str],
) -> tuple[list[dict[str, str]], list[str], int, int]:
    """Build leakage-safe rows and return used ticket ids plus skip counts."""
    rows: list[dict[str, str]] = []
    used_ticket_ids: list[str] = []
    skipped_duplicates = 0
    skipped_holdout = 0
    seen: set[str] = set()

    for record in approved:
        normalized = normalize_text(record.get("text", ""))
        if not normalized:
            skipped_duplicates += 1
            continue
        if normalized in holdout_texts:
            # Never train on a row that is used for evaluation.
            skipped_holdout += 1
            continue
        if normalized in train_texts or normalized in seen:
            skipped_duplicates += 1
            continue

        label = record.get("suggested_label")
        if not isinstance(label, str) or not label.strip():
            skipped_duplicates += 1
            continue

        rows.append(
            {
                TEXT_COLUMN: normalized,
                CATEGORY_COLUMN: "feedback",
                TARGET_COLUMN: label,
            }
        )
        used_ticket_ids.append(record["ticket_id"])
        seen.add(normalized)

    return rows, used_ticket_ids, skipped_duplicates, skipped_holdout


def _next_report_path(reports_dir: Path) -> Path:
    stamp = datetime.now(timezone.utc)
    base = reports_dir / f"retraining_report_{stamp.strftime('%Y%m%d_%H%M%S')}.json"
    if not base.exists():
        return base
    microsecond = reports_dir / (
        f"retraining_report_{stamp.strftime('%Y%m%d_%H%M%S_%f')}.json"
    )
    if not microsecond.exists():
        return microsecond
    counter = 1
    while True:
        candidate = reports_dir / (
            f"retraining_report_{stamp.strftime('%Y%m%d_%H%M%S')}_{counter}.json"
        )
        if not candidate.exists():
            return candidate
        counter += 1


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


def run_retraining(
    processed_path: Path | None = None,
    queue_path: Path | None = None,
    registry_path: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run one controlled retraining cycle and return its actual report."""
    resolved_processed = _resolve_path(processed_path, PROCESSED_DATA_PATH)
    resolved_queue = _resolve_path(queue_path, QUEUE_PATH)
    resolved_registry = _resolve_path(registry_path, REGISTRY_PATH)
    resolved_models = _resolve_path(models_dir, MODELS_DIR)
    resolved_reports = _resolve_path(reports_dir, REPORTS_DIR)

    model_registry.ensure_initial_model(path=resolved_registry)
    registry = model_registry.load_registry(resolved_registry)
    old_version = model_registry.get_active_version(resolved_registry)
    if old_version is None:
        raise RetrainingError("No active model version is registered.")

    registry_before = json.loads(json.dumps(registry))
    artifact_path: Path | None = None
    artifact_created = False
    registered = False

    try:
        old_artifact = model_registry.resolve_artifact_path(
            old_version["artifact_path"]
        )
        old_pipeline = model_registry.validate_model_artifact(old_artifact)

        raw_data = load_processed_data(resolved_processed)
        prepared = prepare_training_data(raw_data)
        split = split_dataset(
            prepared.dataframe,
            random_state=random_state,
        )

        holdout_labels = {
            str(label) for label in split.test[TARGET_COLUMN].tolist()
        }
        old_label_list = [
            str(label)
            for label in old_pipeline.named_steps["classifier"].classes_
        ]
        old_labels = set(old_label_list)
        if not holdout_labels.issubset(old_labels):
            raise RetrainingError(
                "The active model cannot be evaluated on the holdout classes. "
                f"Missing classes: {sorted(holdout_labels - old_labels)}"
            )

        try:
            old_metrics = model_evaluation.evaluate_pipeline(
                old_pipeline, split.test, labels=old_label_list
            )
        except model_evaluation.ModelEvaluationError as exc:
            raise RetrainingError(
                f"The active model could not be evaluated: {exc}"
            ) from exc

        approved = review_queue.approved_training_records(path=resolved_queue)
        feedback_rows, used_ticket_ids, skipped_duplicates, skipped_holdout = (
            _build_feedback_rows(
                approved,
                set(split.train[TEXT_COLUMN].astype(str)),
                set(split.test[TEXT_COLUMN].astype(str)),
            )
        )
        if not feedback_rows:
            raise RetrainingError(
                "No usable approved corrected feedback is available for "
                "retraining. Approve at least one record with an explicit "
                "corrected label; pending, rejected, deferred, and duplicate "
                "records are excluded."
            )

        feedback_frame = pd.DataFrame(
            feedback_rows,
            columns=[TEXT_COLUMN, CATEGORY_COLUMN, TARGET_COLUMN],
        )
        combined_train = pd.concat(
            [
                split.train[[TEXT_COLUMN, TARGET_COLUMN]],
                feedback_frame[[TEXT_COLUMN, TARGET_COLUMN]],
            ],
            axis=0,
            ignore_index=True,
        )

        train_classes = {
            str(label) for label in combined_train[TARGET_COLUMN].tolist()
        }
        if len(train_classes) < 2:
            raise RetrainingError(
                "Retraining needs at least two target classes; found "
                f"{sorted(train_classes)}."
            )
        missing_holdout_classes = holdout_labels - train_classes
        if missing_holdout_classes:
            raise RetrainingError(
                "Retraining training rows are missing holdout classes: "
                f"{sorted(missing_holdout_classes)}"
            )

        new_pipeline = train.build_pipeline()
        try:
            new_pipeline.fit(
                combined_train[TEXT_COLUMN],
                combined_train[TARGET_COLUMN],
            )
        except Exception as exc:
            raise RetrainingError(
                f"Retraining failed while fitting the pipeline: {exc}"
            ) from exc

        try:
            new_metrics = model_evaluation.evaluate_pipeline(
                new_pipeline, split.test, labels=old_label_list
            )
        except model_evaluation.ModelEvaluationError as exc:
            raise RetrainingError(
                f"The retrained model could not be evaluated: {exc}"
            ) from exc

        new_version_id = model_registry.next_version_id(registry)
        artifact_path = (
            resolved_models / f"ticket_model_{new_version_id}.joblib"
        )
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        if artifact_path.exists():
            raise RetrainingError(
                f"Refusing to overwrite an existing model artifact: {artifact_path}"
            )

        try:
            joblib.dump(new_pipeline, artifact_path)
        except Exception as exc:
            # joblib may leave a partial file behind. Only remove a file that
            # did not exist before this attempt.
            artifact_created = artifact_path.is_file()
            raise RetrainingError(
                f"Could not save the retrained model artifact: {exc}"
            ) from exc
        if not artifact_path.is_file() or artifact_path.stat().st_size == 0:
            artifact_created = artifact_path.is_file()
            raise RetrainingError(
                f"Retrained model artifact was not written correctly: {artifact_path}"
            )
        artifact_created = True

        dataset_version_value = (
            f"{model_registry.dataset_version(resolved_processed)}"
            f"+approved-{len(feedback_rows)}"
        )
        training_timestamp = datetime.now(timezone.utc).isoformat()
        record = model_registry.register_version(
            version_id=new_version_id,
            training_time=training_timestamp,
            dataset_version_value=dataset_version_value,
            metrics_summary=model_evaluation.metric_summary(new_metrics),
            artifact_path=artifact_path,
            path=resolved_registry,
            activate=False,
        )
        registered = True

        active_after = model_registry.get_active_version(resolved_registry)
        active_version_after = (
            active_after["version_id"]
            if active_after is not None
            else old_version["version_id"]
        )

        report_path = _next_report_path(resolved_reports)
        report = {
            "old_version_id": old_version["version_id"],
            "new_version_id": new_version_id,
            "training_timestamp": training_timestamp,
            "original_training_samples": len(split.train),
            "approved_feedback_samples_used": len(feedback_rows),
            "combined_training_samples": len(combined_train),
            "dataset_version": dataset_version_value,
            "old_model_metrics": _metric_payload(old_metrics),
            "new_model_metrics": _metric_payload(new_metrics),
            "active_version_after_retraining": active_version_after,
            "artifact_path": record["artifact_path"],
            "training_status": "success",
            "approved_feedback_ticket_ids": used_ticket_ids,
            "skipped_duplicate_feedback_samples": skipped_duplicates,
            "skipped_holdout_feedback_samples": skipped_holdout,
            "original_dataset_samples": len(prepared.dataframe),
            "holdout_samples": len(split.test),
            "random_state": random_state,
            "report_path": str(report_path),
            "training_architecture": "tfidf_logistic_regression",
        }
        _write_json_atomic(report_path, report)
        return report
    except Exception:
        # A failure must leave the previously active model in place. If the
        # registry or an artifact was partially changed, undo those changes.
        if registered:
            model_registry.save_registry(registry_before, resolved_registry)
        if artifact_created and artifact_path is not None:
            try:
                artifact_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def main() -> None:
    """CLI entry point for one controlled retraining run."""
    try:
        report = run_retraining()
    except (RetrainingError, TrainingDataError, FileNotFoundError) as exc:
        raise SystemExit(f"Retraining failed: {exc}") from exc
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
