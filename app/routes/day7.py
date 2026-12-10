"""Day 7 integration routes: batch inference, model info, and retraining."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request

import model_registry
import retraining
import review_queue
from app.logging_config import log_event
from app.schemas.day7 import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchPredictionResult,
    ModelInfoResponse,
    RetrainRequest,
    RetrainResponse,
)
from app.services.model_metadata import (
    ModelMetadataError,
    build_active_model_metadata,
    sync_active_model_metadata,
)
from app.services.review_service import enqueue_low_confidence
from models.pipeline_predict import (
    PipelineArtifactsNotFound,
    predict_ticket_category_pipeline,
)

router = APIRouter(tags=["Day 7 integration"])


def _request_id(request: Request) -> str | None:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else None


@router.post(
    "/predict-batch",
    response_model=BatchPredictionResponse,
    summary="Predict categories for multiple tickets",
)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
) -> BatchPredictionResponse:
    """Classify every ticket in input order and route low confidence to review."""
    request_id = _request_id(request)

    # Two-phase processing: finish all inference before writing any queue
    # records, so an inference failure cannot leave a partial batch side effect.
    predictions: list[tuple[int, str, dict[str, Any]]] = []
    for index, ticket in enumerate(payload.tickets):
        try:
            prediction = predict_ticket_category_pipeline(ticket.text)
        except PipelineArtifactsNotFound as exc:
            log_event(
                "batch_prediction_unavailable",
                level=logging.ERROR,
                endpoint="/predict-batch",
                request_id=request_id,
                error_type=type(exc).__name__,
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    "Prediction model is not available. "
                    "Run `python train.py` or activate a valid model version."
                ),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"ticket {index + 1}: {exc}",
            ) from exc
        except Exception as exc:
            log_event(
                "batch_prediction_failed",
                level=logging.ERROR,
                endpoint="/predict-batch",
                request_id=request_id,
                batch_index=index,
                error_type=type(exc).__name__,
                exc_info=True,
            )
            raise HTTPException(
                status_code=500,
                detail="Batch prediction failed due to an unexpected error.",
            ) from exc
        predictions.append((index, ticket.text, prediction))

    results: list[BatchPredictionResult] = []
    review_required_count = 0
    queued_count = 0
    for index, text, prediction in predictions:
        ticket = payload.tickets[index]
        confidence = float(prediction["confidence"])
        review_required = bool(prediction["review_required"])
        queued = enqueue_low_confidence(
            text=text,
            predicted_category=str(prediction["predicted_category"]),
            confidence=confidence,
            ticket_id=ticket.ticket_id,
        )
        if review_required:
            review_required_count += 1
        if queued:
            queued_count += 1

        log_event(
            "prediction_completed",
            endpoint="/predict-batch",
            request_id=request_id,
            batch_index=index,
            ticket_id=ticket.ticket_id,
            predicted_category=str(prediction["predicted_category"]),
            confidence=round(confidence, 6),
            review_required=review_required,
            queued_for_review=queued,
        )
        results.append(
            BatchPredictionResult(
                index=index,
                ticket_id=ticket.ticket_id,
                predicted_category=str(prediction["predicted_category"]),
                confidence=confidence,
                class_probabilities=prediction["class_probabilities"],
                manual_review=bool(prediction["manual_review"]),
                review_required=review_required,
                top_features=prediction["top_features"],
                queued_for_review=queued,
            )
        )

    log_event(
        "batch_prediction_completed",
        endpoint="/predict-batch",
        request_id=request_id,
        total=len(results),
        review_required_count=review_required_count,
        queued_for_review_count=queued_count,
    )
    return BatchPredictionResponse(
        total=len(results),
        review_required_count=review_required_count,
        queued_for_review_count=queued_count,
        results=results,
    )


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Display active model information",
)
def model_info(request: Request) -> ModelInfoResponse:
    """Return the active version, thresholds, classes, and stored metrics."""
    try:
        metadata = build_active_model_metadata()
    except (ModelMetadataError, model_registry.ModelRegistryError) as exc:
        log_event(
            "model_info_unavailable",
            level=logging.ERROR,
            endpoint="/model-info",
            request_id=_request_id(request),
            error_type=type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail=f"Model information is unavailable. {exc}",
        ) from exc
    except Exception as exc:
        log_event(
            "model_info_failed",
            level=logging.ERROR,
            endpoint="/model-info",
            request_id=_request_id(request),
            error_type=type(exc).__name__,
            exc_info=True,
        )
        raise HTTPException(
            status_code=500,
            detail="Model information failed due to an unexpected error.",
        ) from exc

    return ModelInfoResponse(**metadata)


@router.post(
    "/retrain",
    response_model=RetrainResponse,
    summary="Run controlled retraining from approved feedback",
)
def retrain(
    request: Request,
    payload: RetrainRequest | None = None,
) -> RetrainResponse:
    """Run controlled retraining and register a new inactive model version."""
    action = payload.action if payload is not None else "retrain"
    request_id = _request_id(request)
    log_event(
        "retraining_started",
        endpoint="/retrain",
        request_id=request_id,
        action=action,
    )

    try:
        report = retraining.run_retraining()
    except (
        retraining.RetrainingError,
        review_queue.ReviewQueueError,
        model_registry.ModelRegistryError,
        ValueError,
        FileNotFoundError,
    ) as exc:
        log_event(
            "retraining_failed",
            level=logging.ERROR,
            endpoint="/retrain",
            request_id=request_id,
            action=action,
            error_type=type(exc).__name__,
            reason=str(exc),
        )
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        log_event(
            "retraining_failed",
            level=logging.ERROR,
            endpoint="/retrain",
            request_id=request_id,
            action=action,
            error_type=type(exc).__name__,
            exc_info=True,
        )
        raise HTTPException(
            status_code=500,
            detail="Retraining failed due to an unexpected error.",
        ) from exc

    try:
        sync_active_model_metadata()
    except (ModelMetadataError, model_registry.ModelRegistryError) as exc:
        log_event(
            "model_metadata_update_failed",
            level=logging.WARNING,
            endpoint="/retrain",
            request_id=request_id,
            error_type=type(exc).__name__,
        )

    log_event(
        "retraining_completed",
        endpoint="/retrain",
        request_id=request_id,
        new_version_id=report.get("new_version_id"),
        active_version_id=report.get("active_version_after_retraining"),
        approved_feedback_samples_used=report.get(
            "approved_feedback_samples_used"
        ),
        combined_training_samples=report.get("combined_training_samples"),
        activated=False,
    )

    return RetrainResponse(
        status="success",
        message=(
            "Retraining completed. The new version is registered but remains "
            "inactive until it is explicitly validated and activated."
        ),
        activated=False,
        new_version_id=str(report.get("new_version_id", "")),
        active_version_id=str(report.get("active_version_after_retraining", "")),
        report=report,
    )
