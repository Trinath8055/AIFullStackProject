"""Tests for controlled Day 6 retraining and retraining reports."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import model_evaluation
import model_registry
import retraining
import review_queue
import train
import train_model


def _write_processed_csv(path: Path, dataframe: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe[["model_text", "category"]].to_csv(path, index=False)
    return path


def _save_pipeline(pipeline, path: Path) -> Path:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def _approve(
    queue_path: Path,
    text: str,
    predicted: str,
    corrected: str,
    reviewer: str = "tester",
) -> dict:
    record, _ = review_queue.enqueue_user_flag(
        text=text,
        predicted_category=predicted,
        confidence=0.30,
        corrected_label=corrected,
        reviewer=reviewer,
        path=queue_path,
    )
    return review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="approve",
        reviewer=reviewer,
        review_comment="Test approval.",
        path=queue_path,
    )


def _pending(queue_path: Path, text: str, predicted: str = "General") -> dict:
    record, _ = review_queue.enqueue_user_flag(
        text=text,
        predicted_category=predicted,
        confidence=0.30,
        corrected_label="General",
        reviewer="tester",
        path=queue_path,
    )
    return record


def _reject(queue_path: Path, text: str) -> dict:
    record, _ = review_queue.enqueue_user_flag(
        text=text,
        predicted_category="General",
        confidence=0.30,
        corrected_label="General",
        reviewer="tester",
        path=queue_path,
    )
    return review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="reject",
        reviewer="tester",
        path=queue_path,
    )


def _defer(queue_path: Path, text: str) -> dict:
    record, _ = review_queue.enqueue_user_flag(
        text=text,
        predicted_category="General",
        confidence=0.30,
        corrected_label="General",
        reviewer="tester",
        path=queue_path,
    )
    return review_queue.apply_action(
        ticket_id=record["ticket_id"],
        action="defer",
        reviewer="tester",
        path=queue_path,
    )


@pytest.fixture
def retraining_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_dataframe: pd.DataFrame,
) -> SimpleNamespace:
    """Create a complete isolated retraining environment with an active v1."""
    processed_path = _write_processed_csv(
        tmp_path / "processed.csv", training_dataframe
    )
    raw = train_model.load_processed_data(processed_path)
    prepared = train_model.prepare_training_data(raw)
    split = train_model.split_dataset(prepared.dataframe)
    old_pipeline, _ = train.train_and_evaluate(split.train, split.test)

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    old_model_path = _save_pipeline(
        old_pipeline, models_dir / "model.joblib"
    )
    registry_path = tmp_path / "model_registry.json"
    queue_path = tmp_path / "review_queue.json"
    model_registry.register_version(
        version_id=model_registry.INITIAL_VERSION_ID,
        training_time=datetime.now(timezone.utc).isoformat(),
        dataset_version_value="test-dataset",
        metrics_summary={"accuracy": 0.75},
        artifact_path=old_model_path,
        path=registry_path,
        activate=True,
    )

    monkeypatch.setattr(retraining, "PROCESSED_DATA_PATH", processed_path)
    monkeypatch.setattr(retraining, "QUEUE_PATH", queue_path)
    monkeypatch.setattr(retraining, "REGISTRY_PATH", registry_path)
    monkeypatch.setattr(retraining, "MODELS_DIR", models_dir)
    monkeypatch.setattr(retraining, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(model_registry, "REGISTRY_PATH", registry_path)
    monkeypatch.setattr(review_queue, "QUEUE_PATH", queue_path)

    return SimpleNamespace(
        tmp_path=tmp_path,
        processed_path=processed_path,
        queue_path=queue_path,
        registry_path=registry_path,
        models_dir=models_dir,
        reports_dir=reports_dir,
        old_model_path=old_model_path,
        old_model_bytes=old_model_path.read_bytes(),
        split=split,
    )


def test_retraining_uses_only_approved_corrected_records(
    retraining_env: SimpleNamespace,
) -> None:
    approved_one = _approve(
        retraining_env.queue_path,
        "annual plan refund request",
        "Technical",
        "Billing",
    )
    approved_two = _approve(
        retraining_env.queue_path,
        "sso login loop after password reset",
        "Billing",
        "Account",
    )
    _pending(retraining_env.queue_path, "pending feedback ticket")
    _reject(retraining_env.queue_path, "rejected feedback ticket")
    _defer(retraining_env.queue_path, "deferred feedback ticket")

    report = retraining.run_retraining()

    assert report["training_status"] == "success"
    assert report["approved_feedback_samples_used"] == 2
    assert set(report["approved_feedback_ticket_ids"]) == {
        approved_one["ticket_id"],
        approved_two["ticket_id"],
    }
    assert report["original_training_samples"] == len(retraining_env.split.train)
    assert report["holdout_samples"] == len(retraining_env.split.test)
    assert report["combined_training_samples"] == (
        report["original_training_samples"] + 2
    )
    assert report["active_version_after_retraining"] == (
        model_registry.INITIAL_VERSION_ID
    )

    for metrics in (
        report["old_model_metrics"],
        report["new_model_metrics"],
    ):
        assert set(metrics) >= {
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "per_class",
            "test_samples",
        }
        assert metrics["test_samples"] == len(retraining_env.split.test)
        assert set(metrics["per_class"]) == {
            "Account",
            "Billing",
            "General",
            "Technical",
        }

    artifact_path = model_registry.resolve_artifact_path(
        report["artifact_path"]
    )
    assert artifact_path.is_file()
    assert artifact_path.name.startswith("ticket_model_v2-")
    model_registry.validate_model_artifact(artifact_path)
    assert retraining_env.old_model_path.read_bytes() == (
        retraining_env.old_model_bytes
    )

    registry = model_registry.load_registry(retraining_env.registry_path)
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(registry["versions"]) == 2
    new_version = registry["versions"][1]
    assert new_version["version_id"] == report["new_version_id"]
    assert new_version["active"] is False

    report_path = Path(report["report_path"])
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == report


def test_old_and_new_models_are_evaluated_on_the_same_holdout(
    retraining_env: SimpleNamespace,
) -> None:
    _approve(
        retraining_env.queue_path,
        "duplicate billing charge on annual plan",
        "Technical",
        "Billing",
    )
    report = retraining.run_retraining()

    old_pipeline = model_registry.validate_model_artifact(
        retraining_env.old_model_path
    )
    independent_old_metrics = model_evaluation.evaluate_pipeline(
        old_pipeline, retraining_env.split.test
    )

    assert report["old_model_metrics"]["accuracy"] == pytest.approx(
        independent_old_metrics["accuracy"]
    )
    assert report["old_model_metrics"]["macro_f1"] == pytest.approx(
        independent_old_metrics["macro_f1"]
    )
    assert report["new_model_metrics"]["test_samples"] == len(
        retraining_env.split.test
    )


def test_retraining_skips_duplicate_and_holdout_feedback(
    retraining_env: SimpleNamespace,
) -> None:
    _approve(
        retraining_env.queue_path,
        "new unique approved ticket about a refund",
        "Technical",
        "Billing",
    )
    train_text = str(retraining_env.split.train.iloc[0]["model_text"])
    holdout_text = str(retraining_env.split.test.iloc[0]["model_text"])
    _approve(
        retraining_env.queue_path,
        train_text,
        "Billing",
        "Billing",
    )
    _approve(
        retraining_env.queue_path,
        holdout_text,
        "Technical",
        "Technical",
    )

    report = retraining.run_retraining()

    assert report["approved_feedback_samples_used"] == 1
    assert report["skipped_duplicate_feedback_samples"] == 1
    assert report["skipped_holdout_feedback_samples"] == 1


def test_no_approved_feedback_fails_without_changing_active_model(
    retraining_env: SimpleNamespace,
) -> None:
    _pending(retraining_env.queue_path, "still pending")
    _reject(retraining_env.queue_path, "rejected sample")
    _defer(retraining_env.queue_path, "deferred sample")

    with pytest.raises(retraining.RetrainingError, match="approved"):
        retraining.run_retraining()

    registry = model_registry.load_registry(retraining_env.registry_path)
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(registry["versions"]) == 1
    assert retraining_env.old_model_path.read_bytes() == (
        retraining_env.old_model_bytes
    )
    assert list(retraining_env.models_dir.glob("ticket_model_*")) == []


def test_training_failure_preserves_active_model(
    retraining_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _approve(
        retraining_env.queue_path,
        "approved ticket for the failure test",
        "Technical",
        "Billing",
    )

    class FailingPipeline:
        def fit(self, *args, **kwargs):
            raise RuntimeError("simulated training failure")

    monkeypatch.setattr(retraining.train, "build_pipeline", FailingPipeline)

    with pytest.raises(retraining.RetrainingError, match="simulated"):
        retraining.run_retraining()

    registry = model_registry.load_registry(retraining_env.registry_path)
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(registry["versions"]) == 1
    assert retraining_env.old_model_path.read_bytes() == (
        retraining_env.old_model_bytes
    )
    assert list(retraining_env.models_dir.glob("ticket_model_*")) == []
    assert list(retraining_env.reports_dir.glob("retraining_report_*.json")) == []


def test_insufficient_data_is_rejected_without_new_version(
    retraining_env: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one_class = pd.DataFrame(
        {
            "model_text": ["billing issue one", "billing issue two"],
            "category": ["billing", "billing"],
        }
    )
    one_class_path = _write_processed_csv(tmp_path / "one_class.csv", one_class)
    monkeypatch.setattr(retraining, "PROCESSED_DATA_PATH", one_class_path)
    _approve(
        retraining_env.queue_path,
        "approved ticket for insufficient data test",
        "Billing",
        "Billing",
    )

    with pytest.raises(ValueError):
        retraining.run_retraining()

    registry = model_registry.load_registry(retraining_env.registry_path)
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(registry["versions"]) == 1
    assert retraining_env.old_model_path.read_bytes() == (
        retraining_env.old_model_bytes
    )


def test_artifact_write_failure_removes_partial_file_and_preserves_active_model(
    retraining_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _approve(
        retraining_env.queue_path,
        "approved ticket for the artifact failure test",
        "Technical",
        "Billing",
    )

    def failing_dump(_pipeline, path, *args, **kwargs):
        Path(path).write_bytes(b"partial artifact")
        raise OSError("simulated disk failure")

    monkeypatch.setattr(retraining.joblib, "dump", failing_dump)

    with pytest.raises(retraining.RetrainingError, match="simulated disk"):
        retraining.run_retraining()

    registry = model_registry.load_registry(retraining_env.registry_path)
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(registry["versions"]) == 1
    assert retraining_env.old_model_path.read_bytes() == (
        retraining_env.old_model_bytes
    )
    assert list(retraining_env.models_dir.glob("ticket_model_*")) == []


def test_second_retrain_creates_a_new_version_without_overwriting(
    retraining_env: SimpleNamespace,
) -> None:
    _approve(
        retraining_env.queue_path,
        "repeat retraining approved ticket",
        "Technical",
        "Billing",
    )

    first = retraining.run_retraining()
    second = retraining.run_retraining()

    assert second["new_version_id"] != first["new_version_id"]
    assert second["old_version_id"] == model_registry.INITIAL_VERSION_ID
    assert first["report_path"] != second["report_path"]

    registry = model_registry.load_registry(retraining_env.registry_path)
    assert [record["version_id"] for record in registry["versions"]] == [
        model_registry.INITIAL_VERSION_ID,
        first["new_version_id"],
        second["new_version_id"],
    ]
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    first_artifact = model_registry.resolve_artifact_path(
        first["artifact_path"]
    )
    second_artifact = model_registry.resolve_artifact_path(
        second["artifact_path"]
    )
    assert first_artifact.is_file()
    assert second_artifact.is_file()
    assert first_artifact != second_artifact
    assert Path(first["report_path"]).is_file()
    assert Path(second["report_path"]).is_file()


def test_retraining_report_filename_matches_required_pattern(
    retraining_env: SimpleNamespace,
) -> None:
    _approve(
        retraining_env.queue_path,
        "report filename unique approved ticket",
        "Technical",
        "Billing",
    )
    report = retraining.run_retraining()
    name = Path(report["report_path"]).name

    assert re.fullmatch(
        r"retraining_report_\d{8}_\d{6}(?:_\d+)?\.json", name
    )
