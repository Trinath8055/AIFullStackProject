"""Day 7 configuration loading and validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import config


def _write_config(path: Path, **overrides: object) -> Path:
    payload = {
        "model_artifact_path": "models/model.joblib",
        "review_queue_path": "data/review_queue/review_queue.json",
        "feedback_path": "logs/feedback.jsonl",
        "model_registry_path": "metadata/model_registry.json",
        "model_metadata_path": "artifacts/model_metadata.json",
        "confidence_threshold": 0.6,
        "review_queue_threshold": 0.65,
        "model_version": "v1-initial",
        "logging_level": "INFO",
        "max_batch_size": 100,
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_settings_reads_json_and_resolves_relative_paths(
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path / "config.json",
        model_artifact_path="custom/model.joblib",
        reports_dir="custom-reports",
        confidence_threshold=0.71,
        review_queue_threshold=0.8,
        max_batch_size=25,
    )

    settings = config.load_settings(config_path)

    assert settings.config_path == config_path.resolve()
    assert settings.model_artifact_path == (
        config.BASE_DIR / "custom" / "model.joblib"
    ).resolve()
    assert settings.reports_dir == (config.BASE_DIR / "custom-reports").resolve()
    assert settings.review_threshold == pytest.approx(0.71)
    assert settings.queue_threshold == pytest.approx(0.8)
    assert settings.max_batch_size == 25
    assert settings.model_version == "v1-initial"


def test_environment_overrides_take_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _write_config(tmp_path / "config.json")
    monkeypatch.setenv("VJ_REVIEW_THRESHOLD", "0.91")
    monkeypatch.setenv("VJ_REVIEW_QUEUE_THRESHOLD", "0.93")
    monkeypatch.setenv("VJ_LOG_LEVEL", "debug")
    monkeypatch.setenv("VJ_MAX_BATCH_SIZE", "7")

    settings = config.load_settings(config_path)

    assert settings.review_threshold == pytest.approx(0.91)
    assert settings.queue_threshold == pytest.approx(0.93)
    assert settings.log_level == "DEBUG"
    assert settings.max_batch_size == 7


def test_missing_default_config_uses_builtin_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(config.CONFIG_PATH_ENV_VAR, raising=False)
    monkeypatch.delenv(config.CONFIDENCE_THRESHOLD_ENV_VAR, raising=False)
    monkeypatch.delenv(config.REVIEW_THRESHOLD_ENV_VAR, raising=False)
    monkeypatch.delenv(config.QUEUE_THRESHOLD_ENV_VAR, raising=False)
    monkeypatch.delenv("VJ_MAX_BATCH_SIZE", raising=False)
    monkeypatch.delenv("VJ_LOG_LEVEL", raising=False)
    monkeypatch.delenv("VJ_LOGGING_LEVEL", raising=False)
    monkeypatch.delenv("VJ_MODEL_VERSION", raising=False)
    monkeypatch.setattr(
        config, "DEFAULT_CONFIG_PATH", tmp_path / "does-not-exist.json"
    )

    settings = config.load_settings()

    assert settings.config_path is None
    assert settings.review_threshold == config.DEFAULT_REVIEW_THRESHOLD
    assert settings.queue_threshold == config.DEFAULT_QUEUE_THRESHOLD
    assert settings.max_batch_size == config.DEFAULT_MAX_BATCH_SIZE
    assert settings.log_level == "INFO"


def test_missing_explicit_config_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigurationError, match="not found"):
        config.load_settings(tmp_path / "missing-config.json")


def test_malformed_json_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(config.ConfigurationError, match="not valid JSON"):
        config.load_settings(config_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("confidence_threshold", 1.5),
        ("confidence_threshold", -0.1),
        ("confidence_threshold", "not-a-number"),
        ("confidence_threshold", True),
        ("review_queue_threshold", 2),
        ("logging_level", "LOUD"),
        ("max_batch_size", 0),
        ("max_batch_size", 3.5),
        ("max_batch_size", config.MAX_BATCH_SIZE_LIMIT + 1),
        ("model_version", "bad version with spaces"),
    ],
)
def test_invalid_configuration_values_are_rejected(
    tmp_path: Path, key: str, value: object
) -> None:
    config_path = _write_config(tmp_path / "config.json", **{key: value})

    with pytest.raises(config.ConfigurationError):
        config.load_settings(config_path)


def test_json_aliases_remain_supported(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "review_threshold": 0.55,
                "log_level": "WARNING",
            }
        ),
        encoding="utf-8",
    )

    settings = config.load_settings(path)

    assert settings.review_threshold == pytest.approx(0.55)
    assert settings.log_level == "WARNING"


def test_runtime_threshold_loader_uses_current_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(config.REVIEW_THRESHOLD_ENV_VAR, raising=False)
    monkeypatch.delenv(config.CONFIDENCE_THRESHOLD_ENV_VAR, raising=False)
    monkeypatch.delenv(config.QUEUE_THRESHOLD_ENV_VAR, raising=False)
    monkeypatch.setattr(config, "REVIEW_THRESHOLD", 0.77)
    monkeypatch.setattr(config, "REVIEW_QUEUE_THRESHOLD", 0.88)

    assert config.load_review_threshold() == pytest.approx(0.77)
    assert config.load_queue_threshold() == pytest.approx(0.88)
