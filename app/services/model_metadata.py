"""Consolidated model metadata for the Day 7 production API.

The model registry remains the source of truth for version activation.
``artifacts/model_metadata.json`` is a small, human-readable snapshot of the
currently active model plus the latest registered version. It deliberately
stores repository-relative artifact paths so metadata can be shared without
leaking machine-specific absolute paths.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
import model_registry
from app.version import APP_VERSION as APPLICATION_VERSION

MODEL_ARCHITECTURE = "TF-IDF + Logistic Regression"


class ModelMetadataError(RuntimeError):
    """Raised when model metadata cannot be built or saved safely."""


def _display_path(path: Path | str) -> str:
    """Return a repository-relative path when possible."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(config.BASE_DIR.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def build_active_model_metadata(
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Build metadata for the active model and latest registered version."""
    registry = model_registry.ensure_initial_model(path=registry_path)
    active = model_registry.get_active_version(path=registry_path)
    if active is None:
        raise ModelMetadataError("No active model version is registered.")

    artifact = model_registry.resolve_artifact_path(active["artifact_path"])
    try:
        pipeline = model_registry.validate_model_artifact(artifact)
    except model_registry.ModelArtifactError as exc:
        raise ModelMetadataError(str(exc)) from exc

    classes = [
        str(label)
        for label in pipeline.named_steps["classifier"].classes_
    ]
    latest = registry["versions"][-1] if registry["versions"] else active
    now = datetime.now(timezone.utc).isoformat()

    return {
        "model_version": active["version_id"],
        "active_version_id": active["version_id"],
        "latest_registered_version_id": latest["version_id"],
        "artifact_path": active["artifact_path"],
        "artifact_exists": artifact.is_file(),
        "architecture": MODEL_ARCHITECTURE,
        "classes": classes,
        "dataset_version": active["dataset_version"],
        "training_time": active["training_time"],
        "metrics_summary": active["metrics_summary"],
        "review_threshold": config.REVIEW_THRESHOLD,
        "confidence_threshold": config.REVIEW_THRESHOLD,
        "queue_threshold": config.REVIEW_QUEUE_THRESHOLD,
        "supported_labels": sorted(config.SUPPORTED_LABELS),
        "total_registered_versions": len(registry["versions"]),
        "model_metadata_path": _display_path(config.MODEL_METADATA_PATH),
        "application_version": APPLICATION_VERSION,
        "updated_at": now,
    }


def write_model_metadata(
    metadata: dict[str, Any],
    path: Path | None = None,
) -> Path:
    """Atomically write the consolidated metadata snapshot."""
    resolved = Path(path) if path is not None else config.MODEL_METADATA_PATH
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        temporary = resolved.with_name(resolved.name + ".tmp")
        temporary.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, resolved)
    except OSError as exc:
        raise ModelMetadataError(
            f"Model metadata could not be saved: {resolved}"
        ) from exc
    return resolved


def _read_existing_metadata(path: Path) -> dict[str, Any] | None:
    """Return an existing metadata object, or None when missing/invalid."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def sync_active_model_metadata(
    registry_path: Path | None = None,
    metadata_path: Path | None = None,
) -> dict[str, Any]:
    """Build and persist metadata for the current active model.

    The write is idempotent: when every field except ``updated_at`` already
    matches, the existing snapshot (and its original timestamp) is kept. This
    prevents routine application restarts from rewriting tracked evidence.
    """
    metadata = build_active_model_metadata(registry_path=registry_path)
    resolved = (
        Path(metadata_path)
        if metadata_path is not None
        else config.MODEL_METADATA_PATH
    )
    metadata["model_metadata_path"] = _display_path(resolved)

    existing = _read_existing_metadata(resolved)
    if existing is not None:
        existing_core = {
            key: value for key, value in existing.items() if key != "updated_at"
        }
        metadata_core = {
            key: value for key, value in metadata.items() if key != "updated_at"
        }
        if existing_core == metadata_core:
            return existing

    write_model_metadata(metadata, resolved)
    return metadata
