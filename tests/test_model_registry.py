"""Tests for the Day 6 model registry and version activation."""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import pytest

import model_registry
import train
import train_model
from models import pipeline_predict as inference


def _training_dataframe() -> pd.DataFrame:
    rows = [
        ("alpha problem", "authentication"),
        ("alpha login", "authentication"),
        ("alpha access", "authentication"),
        ("beta invoice", "billing"),
        ("beta charge", "billing"),
        ("beta refund", "billing"),
    ]
    return pd.DataFrame(rows, columns=["model_text", "category"])


def _trained_pipeline(swap_labels: bool = False):
    dataframe = _training_dataframe()
    prepared = train_model.prepare_training_data(dataframe)
    split = train_model.split_dataset(prepared.dataframe)
    pipeline, _ = train.train_and_evaluate(split.train, split.test)
    if swap_labels:
        # Fit a second, deliberately different pipeline on the same text so
        # activation can be observed through an actual prediction change.
        swapped = prepared.dataframe.copy()
        mapping = {"Account": "Billing", "Billing": "Account"}
        swapped["target_category"] = swapped["target_category"].map(mapping)
        pipeline = train.build_pipeline()
        pipeline.fit(swapped["model_text"], swapped["target_category"])
    return pipeline


def _save_model(pipeline, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def _register_initial(registry_path: Path, model_path: Path) -> dict:
    return model_registry.register_initial_model(
        model_path=model_path,
        metrics_summary={"accuracy": 0.75, "labels": ["Account", "Billing"]},
        path=registry_path,
    )


def test_initial_model_registration_is_active_and_idempotent(
    tmp_path: Path,
) -> None:
    registry_path = tmp_path / "model_registry.json"
    model_path = _save_model(_trained_pipeline(), tmp_path / "model.joblib")
    original_bytes = model_path.read_bytes()

    record = _register_initial(registry_path, model_path)
    assert record["version_id"] == model_registry.INITIAL_VERSION_ID
    assert record["active"] is True
    assert record["metrics_summary"]["accuracy"] == 0.75

    again = _register_initial(registry_path, model_path)
    assert again["version_id"] == model_registry.INITIAL_VERSION_ID

    registry = model_registry.load_registry(registry_path)
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(registry["versions"]) == 1
    assert model_path.read_bytes() == original_bytes


def test_register_version_does_not_activate_it(tmp_path: Path) -> None:
    registry_path = tmp_path / "model_registry.json"
    model_v1 = _save_model(_trained_pipeline(), tmp_path / "v1.joblib")
    model_v2 = _save_model(
        _trained_pipeline(swap_labels=True), tmp_path / "v2.joblib"
    )
    _register_initial(registry_path, model_v1)

    record = model_registry.register_version(
        version_id="v2-test",
        training_time=datetime.now(timezone.utc).isoformat(),
        dataset_version_value="test-dataset",
        metrics_summary={"accuracy": 0.9},
        artifact_path=model_v2,
        path=registry_path,
        activate=False,
    )

    assert record["active"] is False
    registry = model_registry.load_registry(registry_path)
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID
    assert len(registry["versions"]) == 2
    assert model_registry.get_active_artifact_path(path=registry_path) == model_v1


def test_activate_version_switches_the_active_pointer(tmp_path: Path) -> None:
    registry_path = tmp_path / "model_registry.json"
    model_v1 = _save_model(_trained_pipeline(), tmp_path / "v1.joblib")
    model_v2 = _save_model(
        _trained_pipeline(swap_labels=True), tmp_path / "v2.joblib"
    )
    _register_initial(registry_path, model_v1)
    model_registry.register_version(
        version_id="v2-test",
        training_time=datetime.now(timezone.utc).isoformat(),
        dataset_version_value="test-dataset",
        metrics_summary={"accuracy": 0.9},
        artifact_path=model_v2,
        path=registry_path,
    )

    activated = model_registry.activate_version("v2-test", path=registry_path)

    assert activated["version_id"] == "v2-test"
    registry = model_registry.load_registry(registry_path)
    assert registry["active_version_id"] == "v2-test"
    assert [record["active"] for record in registry["versions"]] == [False, True]
    assert model_registry.get_active_artifact_path(path=registry_path) == model_v2
    assert model_v1.exists() and model_v2.exists()


def test_activate_unknown_version_raises_not_found(tmp_path: Path) -> None:
    registry_path = tmp_path / "model_registry.json"
    with pytest.raises(model_registry.ModelVersionNotFound):
        model_registry.activate_version("missing", path=registry_path)


def test_invalid_artifact_cannot_be_activated(tmp_path: Path) -> None:
    registry_path = tmp_path / "model_registry.json"
    model_v1 = _save_model(_trained_pipeline(), tmp_path / "v1.joblib")
    _register_initial(registry_path, model_v1)

    registry = model_registry.load_registry(registry_path)
    registry["versions"].append(
        {
            "version_id": "v2-bad",
            "training_time": datetime.now(timezone.utc).isoformat(),
            "dataset_version": "test-dataset",
            "metrics_summary": {},
            "artifact_path": str(tmp_path / "missing.joblib"),
            "active": False,
        }
    )
    model_registry.save_registry(registry, registry_path)

    with pytest.raises(model_registry.ModelArtifactError):
        model_registry.activate_version("v2-bad", path=registry_path)

    registry = model_registry.load_registry(registry_path)
    assert registry["active_version_id"] == model_registry.INITIAL_VERSION_ID


def test_registry_rejects_duplicate_version_ids(tmp_path: Path) -> None:
    registry_path = tmp_path / "model_registry.json"
    model_path = _save_model(_trained_pipeline(), tmp_path / "model.joblib")
    _register_initial(registry_path, model_path)
    registry = model_registry.load_registry(registry_path)
    registry["versions"].append(dict(registry["versions"][0]))
    model_registry.save_registry(registry, registry_path)

    with pytest.raises(model_registry.ModelRegistryError, match="Duplicate"):
        model_registry.load_registry(registry_path)


def test_registry_rejects_inconsistent_active_flag(tmp_path: Path) -> None:
    registry_path = tmp_path / "model_registry.json"
    model_path = _save_model(_trained_pipeline(), tmp_path / "model.joblib")
    _register_initial(registry_path, model_path)
    registry = model_registry.load_registry(registry_path)
    registry["active_version_id"] = None
    model_registry.save_registry(registry, registry_path)

    with pytest.raises(model_registry.ModelRegistryError, match="active"):
        model_registry.load_registry(registry_path)


def test_malformed_registry_json_is_reported(tmp_path: Path) -> None:
    registry_path = tmp_path / "model_registry.json"
    registry_path.write_text("{not json", encoding="utf-8")

    with pytest.raises(model_registry.ModelRegistryError, match="unreadable"):
        model_registry.load_registry(registry_path)


def test_empty_registry_falls_back_to_supplied_model(tmp_path: Path) -> None:
    fallback = tmp_path / "fallback.joblib"
    assert (
        model_registry.get_active_artifact_path(
            fallback=fallback, path=tmp_path / "missing.json"
        )
        == fallback
    )


def test_predictions_use_newly_activated_model(tmp_path: Path) -> None:
    registry_path = tmp_path / "model_registry.json"
    model_v1 = _save_model(_trained_pipeline(), tmp_path / "v1.joblib")
    model_v2 = _save_model(
        _trained_pipeline(swap_labels=True), tmp_path / "v2.joblib"
    )

    # The autouse test fixture has already redirected the registry path. Use
    # the module default so this test exercises the same code path as the API.
    model_registry.save_registry(
        {"active_version_id": None, "versions": []}, registry_path
    )
    model_registry.REGISTRY_PATH = registry_path
    model_registry.register_version(
        version_id="v1-test",
        training_time=datetime.now(timezone.utc).isoformat(),
        dataset_version_value="test-dataset",
        metrics_summary={},
        artifact_path=model_v1,
        path=registry_path,
        activate=True,
    )
    model_registry.register_version(
        version_id="v2-test",
        training_time=datetime.now(timezone.utc).isoformat(),
        dataset_version_value="test-dataset",
        metrics_summary={},
        artifact_path=model_v2,
        path=registry_path,
    )

    inference.clear_pipeline_cache()
    first = inference.predict_ticket_category_pipeline("alpha problem")
    assert first["predicted_category"] == "Account"

    model_registry.activate_version("v2-test", path=registry_path)
    inference.clear_pipeline_cache()
    second = inference.predict_ticket_category_pipeline("alpha problem")
    assert second["predicted_category"] == "Billing"
    assert first["predicted_category"] != second["predicted_category"]
    inference.clear_pipeline_cache()
