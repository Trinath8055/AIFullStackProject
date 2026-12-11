"""Day 8 consolidated system status for the operations dashboard."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter

import config
import model_registry
import review_queue
from app.schemas.chat import (
    ApplicationStatus,
    ClassifierStatus,
    LLMStatus,
    ReviewQueueStatus,
    SystemStatusResponse,
)
from app.services.llm_service import LLMError, LLMSettings
from app.version import APP_VERSION

router = APIRouter(tags=["Day 8 system"])

PROCESS_STARTED_AT = time.monotonic()
MODEL_ARCHITECTURE = "TF-IDF + Logistic Regression"


def _llm_status() -> LLMStatus:
    """Read provider configuration without touching the network."""
    try:
        settings = LLMSettings.from_environment()
    except LLMError as exc:
        return LLMStatus(
            status="misconfigured",
            configured=False,
            streaming=False,
            detail=exc.message,
        )
    if not settings.is_configured:
        return LLMStatus(
            status="not_configured",
            configured=False,
            model=settings.model,
            provider_host=settings.provider_host,
            streaming=True,
            detail="Set VJ_LLM_API_KEY on the server to enable chat.",
        )
    return LLMStatus(
        status="ready",
        configured=True,
        model=settings.model,
        provider_host=settings.provider_host,
        streaming=True,
    )


def _classifier_status() -> ClassifierStatus:
    """Inspect the active registry entry without loading the joblib artifact."""
    try:
        registry = model_registry.load_registry()
    except model_registry.ModelRegistryError as exc:
        return ClassifierStatus(status="unavailable", detail=str(exc))

    active_version_id = registry.get("active_version_id")
    if not isinstance(active_version_id, str) or not active_version_id:
        return ClassifierStatus(
            status="uninitialized",
            detail="No active classifier version is registered.",
        )

    record = next(
        (
            version
            for version in registry["versions"]
            if version["version_id"] == active_version_id
        ),
        None,
    )
    if record is None:
        return ClassifierStatus(
            status="unavailable",
            active_version_id=active_version_id,
            detail="The active version is missing from the registry.",
        )

    artifact = model_registry.resolve_artifact_path(record["artifact_path"])
    exists = artifact.is_file()
    return ClassifierStatus(
        status="ready" if exists else "unavailable",
        active_version_id=active_version_id,
        architecture=MODEL_ARCHITECTURE,
        artifact_exists=exists,
        detail=None if exists else "The active model artifact is missing.",
    )


def _review_queue_status() -> ReviewQueueStatus:
    """Report pending review volume without changing queue state."""
    try:
        records = review_queue.load_queue()
    except review_queue.ReviewQueueError as exc:
        return ReviewQueueStatus(status="unavailable", detail=str(exc))
    pending = sum(1 for record in records if record["status"] == "pending")
    return ReviewQueueStatus(
        status="ready",
        pending_count=pending,
        total_count=len(records),
    )


def build_system_status() -> dict[str, Any]:
    """Build one consistent, non-secret status snapshot."""
    llm = _llm_status()
    classifier = _classifier_status()
    queue = _review_queue_status()
    healthy = (
        llm.status == "ready"
        and classifier.status == "ready"
        and queue.status == "ready"
    )
    return {
        "status": "ok" if healthy else "degraded",
        "application": ApplicationStatus(
            version=APP_VERSION,
            uptime_seconds=max(0, int(time.monotonic() - PROCESS_STARTED_AT)),
        ),
        "llm": llm,
        "classifier": classifier,
        "review_queue": queue,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


@router.get(
    "/system/status",
    response_model=SystemStatusResponse,
    summary="Consolidated API, LLM, classifier, and queue health",
)
def system_status() -> SystemStatusResponse:
    """Return a dashboard-friendly health snapshot with no secrets."""
    return SystemStatusResponse(**build_system_status())


@router.get(
    "/system/config",
    summary="Non-secret runtime configuration summary",
)
def system_config() -> dict[str, Any]:
    """Expose operational limits that the UI is allowed to display."""
    return {
        "application_version": APP_VERSION,
        "config_source": config.CONFIG_SOURCE,
        "review_threshold": config.REVIEW_THRESHOLD,
        "queue_threshold": config.REVIEW_QUEUE_THRESHOLD,
        "max_batch_size": config.MAX_BATCH_SIZE,
        "log_level": config.LOG_LEVEL,
        "cors_origin_count": len(config.CORS_ORIGINS),
    }
