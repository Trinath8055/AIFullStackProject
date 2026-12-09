"""Model version registry for Day 6.

The registry is the source of truth for which saved model artifact is active.
It is intentionally independent of the inference cache so activation can switch
models without retraining or restarting the application.

Every version keeps its own artifact path. Retraining never overwrites an
existing artifact, and activation only changes the registry pointer after the
selected file has been loaded and validated.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

BASE_DIR = Path(__file__).resolve().parent
REGISTRY_PATH = BASE_DIR / "metadata" / "model_registry.json"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "model.joblib"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
METRICS_PATH = BASE_DIR / "reports" / "metrics_latest.json"
INITIAL_VERSION_ID = "v1-initial"


class ModelRegistryError(RuntimeError):
    """Raised when the registry or a model artifact is invalid."""


class ModelVersionNotFound(ModelRegistryError, LookupError):
    """Raised when a requested version id is not registered."""


class ModelArtifactError(ModelRegistryError):
    """Raised when a registered model file cannot be used safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_path(path: Path | None, default: Path) -> Path:
    return default if path is None else Path(path)


def _empty_registry() -> dict[str, Any]:
    return {"active_version_id": None, "versions": []}


def _artifact_path_for_storage(path: str | Path) -> str:
    """Store repository artifacts as relative paths and tests as absolute."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def load_registry(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the registry; a missing file is an empty registry."""
    resolved = _resolve_path(path, REGISTRY_PATH)
    if not resolved.exists():
        return _empty_registry()
    if not resolved.is_file():
        raise ModelRegistryError(f"Model registry path is not a file: {resolved}")

    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelRegistryError(
            f"Model registry is unreadable or invalid: {resolved}"
        ) from exc

    if not isinstance(data, dict):
        raise ModelRegistryError("Model registry must contain a JSON object.")
    versions = data.get("versions")
    if not isinstance(versions, list):
        raise ModelRegistryError("Model registry must contain a 'versions' list.")

    seen: set[str] = set()
    for record in versions:
        if not isinstance(record, dict):
            raise ModelRegistryError("Every model version must be a JSON object.")
        version_id = record.get("version_id")
        if not isinstance(version_id, str) or not version_id.strip():
            raise ModelRegistryError("Every model version needs a non-empty version_id.")
        if version_id in seen:
            raise ModelRegistryError(f"Duplicate model version_id: {version_id}")
        seen.add(version_id)

        for field in ("training_time", "dataset_version"):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ModelRegistryError(
                    f"Model version {version_id!r} needs a non-empty {field}."
                )

        artifact_path = record.get("artifact_path")
        if not isinstance(artifact_path, str) or not artifact_path.strip():
            raise ModelRegistryError(
                f"Model version {version_id!r} needs an artifact_path."
            )

        metrics = record.get("metrics_summary")
        if not isinstance(metrics, dict):
            raise ModelRegistryError(
                f"Model version {version_id!r} needs a metrics_summary object."
            )

        active = record.get("active", False)
        if not isinstance(active, bool):
            raise ModelRegistryError(
                f"Model version {version_id!r} has a non-boolean active flag."
            )

    active_version_id = data.get("active_version_id")
    if active_version_id is not None:
        if not isinstance(active_version_id, str):
            raise ModelRegistryError("active_version_id must be a string or null.")
        if active_version_id not in seen:
            raise ModelRegistryError(
                "active_version_id does not match a registered version."
            )
        active_records = [
            record
            for record in versions
            if record["version_id"] == active_version_id
        ]
        if len(active_records) != 1 or not active_records[0].get("active"):
            raise ModelRegistryError(
                "The active registry entry is inconsistent with active_version_id."
            )
    elif any(record.get("active") for record in versions):
        raise ModelRegistryError(
            "A model version is marked active but active_version_id is null."
        )

    return {
        "active_version_id": active_version_id,
        "versions": versions,
    }


def save_registry(registry: dict[str, Any], path: Path | None = None) -> Path:
    """Write the registry atomically so a crash cannot leave partial JSON."""
    resolved = _resolve_path(path, REGISTRY_PATH)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(resolved.name + ".tmp")
    temporary.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, resolved)
    return resolved


def resolve_artifact_path(artifact_path: str | Path) -> Path:
    """Resolve a registry artifact path relative to the project root."""
    path = Path(artifact_path)
    return path if path.is_absolute() else BASE_DIR / path


def validate_model_artifact(path: str | Path) -> Any:
    """Load a model file and verify that it is usable for prediction.

    The project uses one complete scikit-learn Pipeline. Requiring the
    ``tfidf`` and ``classifier`` steps prevents activating an unrelated joblib
    object by mistake.
    """
    resolved = resolve_artifact_path(path)
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise ModelArtifactError(f"Model artifact is missing or empty: {resolved}")
    try:
        pipeline = joblib.load(resolved)
    except Exception as exc:
        raise ModelArtifactError(
            f"Model artifact could not be loaded: {resolved}"
        ) from exc

    if not hasattr(pipeline, "predict") or not hasattr(pipeline, "predict_proba"):
        raise ModelArtifactError(
            "Model artifact must provide predict() and predict_proba()."
        )

    named_steps = getattr(pipeline, "named_steps", None)
    if not isinstance(named_steps, dict):
        raise ModelArtifactError("Model artifact must be a scikit-learn Pipeline.")
    if "tfidf" not in named_steps:
        raise ModelArtifactError("Model artifact must contain a 'tfidf' step.")

    classifier = named_steps.get("classifier")
    if classifier is None or not hasattr(classifier, "classes_"):
        raise ModelArtifactError("Model artifact is missing classifier classes.")
    if len(getattr(classifier, "classes_", [])) < 2:
        raise ModelArtifactError("Model artifact must contain at least two classes.")
    return pipeline


def dataset_version(path: Path | None = None) -> str:
    """Return a stable short version for the processed training dataset."""
    resolved = _resolve_path(path, PROCESSED_DATA_PATH)
    if not resolved.is_file():
        return "processed-data-missing"
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()[:12]
    return f"processed-tickets-{digest}"


def _metrics_from_report(path: Path | None = None) -> dict[str, Any]:
    """Build a compact initial metrics summary from the Day 4 report."""
    resolved = _resolve_path(path, METRICS_PATH)
    if not resolved.is_file():
        return {}
    try:
        report = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}

    summary: dict[str, Any] = {}
    for source_key, target_key in (
        ("accuracy", "accuracy"),
        ("macro_precision", "macro_precision"),
        ("macro_recall", "macro_recall"),
        ("macro_f1", "macro_f1"),
        ("test_rows", "test_samples"),
        ("labels", "labels"),
    ):
        if source_key in report:
            summary[target_key] = report[source_key]
    if summary:
        summary["source"] = "reports/metrics_latest.json"
    return summary


def register_initial_model(
    model_path: Path | None = None,
    metrics_summary: dict[str, Any] | None = None,
    path: Path | None = None,
    dataset_version_value: str | None = None,
) -> dict[str, Any]:
    """Register the existing Day 4 model once as the initial active version."""
    registry = load_registry(path)
    for record in registry["versions"]:
        if record["version_id"] == INITIAL_VERSION_ID:
            if registry["active_version_id"] is None:
                for existing in registry["versions"]:
                    existing["active"] = (
                        existing["version_id"] == INITIAL_VERSION_ID
                    )
                registry["active_version_id"] = INITIAL_VERSION_ID
                save_registry(registry, path)
                for existing in registry["versions"]:
                    if existing["version_id"] == INITIAL_VERSION_ID:
                        return existing
            return record

    resolved_model = _resolve_path(model_path, DEFAULT_MODEL_PATH)
    validate_model_artifact(resolved_model)
    training_time = datetime.fromtimestamp(
        resolved_model.stat().st_mtime, tz=timezone.utc
    ).isoformat()
    activate = registry["active_version_id"] is None
    record = {
        "version_id": INITIAL_VERSION_ID,
        "training_time": training_time,
        "dataset_version": (
            dataset_version_value
            if dataset_version_value is not None
            else dataset_version()
        ),
        "metrics_summary": (
            metrics_summary
            if metrics_summary is not None
            else _metrics_from_report()
        ),
        "artifact_path": _artifact_path_for_storage(resolved_model),
        "active": activate,
    }
    registry["versions"].append(record)
    if activate:
        registry["active_version_id"] = INITIAL_VERSION_ID
    save_registry(registry, path)
    return record


def ensure_initial_model(
    model_path: Path | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Return a registry with at least one version, registering v1 if needed."""
    registry = load_registry(path)
    if registry["versions"]:
        return registry
    register_initial_model(model_path=model_path, path=path)
    return load_registry(path)


def next_version_id(registry: dict[str, Any]) -> str:
    """Return a new unique version id with an increasing numeric prefix."""
    highest = 0
    for record in registry["versions"]:
        version_id = str(record["version_id"])
        prefix = version_id[1:].split("-", 1)[0] if version_id.startswith("v") else ""
        if prefix.isdigit():
            highest = max(highest, int(prefix))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"v{highest + 1}-{stamp}"


def register_version(
    version_id: str,
    training_time: str,
    dataset_version_value: str,
    metrics_summary: dict[str, Any],
    artifact_path: str | Path,
    path: Path | None = None,
    activate: bool = False,
) -> dict[str, Any]:
    """Register a retrained artifact without activating it automatically."""
    if not isinstance(version_id, str) or not version_id.strip():
        raise ModelRegistryError("version_id must be a non-empty string.")
    if not isinstance(training_time, str) or not training_time.strip():
        raise ModelRegistryError("training_time must be a non-empty string.")
    if not isinstance(dataset_version_value, str) or not dataset_version_value.strip():
        raise ModelRegistryError("dataset_version must be a non-empty string.")
    if not isinstance(metrics_summary, dict):
        raise ModelRegistryError("metrics_summary must be a JSON object.")

    registry = load_registry(path)
    if any(record["version_id"] == version_id for record in registry["versions"]):
        raise ModelRegistryError(f"Model version already exists: {version_id}")

    validate_model_artifact(artifact_path)
    record = {
        "version_id": version_id,
        "training_time": training_time,
        "dataset_version": dataset_version_value,
        "metrics_summary": metrics_summary,
        "artifact_path": _artifact_path_for_storage(artifact_path),
        "active": False,
    }

    if activate:
        for existing in registry["versions"]:
            existing["active"] = False
        record["active"] = True
        registry["active_version_id"] = version_id

    registry["versions"].append(record)
    save_registry(registry, path)
    return record


def get_version(version_id: str, path: Path | None = None) -> dict[str, Any]:
    """Return one registered version or raise a clear not-found error."""
    registry = load_registry(path)
    for record in registry["versions"]:
        if record["version_id"] == version_id:
            return record
    raise ModelVersionNotFound(f"Model version not found: {version_id}")


def get_active_version(path: Path | None = None) -> dict[str, Any] | None:
    """Return the active version record, or None when nothing is active."""
    registry = load_registry(path)
    active_id = registry.get("active_version_id")
    if not active_id:
        return None
    for record in registry["versions"]:
        if record["version_id"] == active_id:
            return record
    raise ModelRegistryError("Registry active version is missing.")


def get_active_artifact_path(
    fallback: Path | None = None,
    path: Path | None = None,
) -> Path:
    """Return the active artifact path, or the fallback when none is active."""
    active = get_active_version(path)
    if active is None:
        return _resolve_path(fallback, DEFAULT_MODEL_PATH)
    artifact = resolve_artifact_path(active["artifact_path"])
    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise ModelArtifactError(
            f"Active model artifact is missing or empty: {artifact}"
        )
    return artifact


def activate_version(version_id: str, path: Path | None = None) -> dict[str, Any]:
    """Validate and activate one registered model version."""
    registry = load_registry(path)
    selected = None
    for record in registry["versions"]:
        if record["version_id"] == version_id:
            selected = record
            break
    if selected is None:
        raise ModelVersionNotFound(f"Model version not found: {version_id}")

    validate_model_artifact(selected["artifact_path"])
    for record in registry["versions"]:
        record["active"] = record["version_id"] == version_id
    registry["active_version_id"] = version_id
    save_registry(registry, path)
    return selected


def main() -> None:
    """Register the existing model if needed and print the registry."""
    if not load_registry()["versions"]:
        register_initial_model()
    print(json.dumps(load_registry(), indent=2))


if __name__ == "__main__":
    main()
