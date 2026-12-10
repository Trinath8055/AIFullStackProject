"""Request and response models for Day 7 production endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

import config
from feedback_log import FeedbackValidationError, validate_ticket_id
from preprocess import normalize_text

MAX_TICKET_TEXT_LENGTH = 5000
SUPPORTED_RETRAINING_ACTIONS = frozenset({"retrain"})


class TopFeature(BaseModel):
    """One TF-IDF token that contributed positively to the predicted class."""

    token: str = Field(min_length=1)
    importance: float = Field(gt=0.0)


class BatchTicket(BaseModel):
    """One ticket inside a batch prediction request."""

    ticket_id: str | None = Field(
        default=None,
        max_length=100,
        description="Optional caller ticket identifier.",
    )
    text: str = Field(
        min_length=1,
        max_length=MAX_TICKET_TEXT_LENGTH,
        description="Ticket text to classify.",
    )

    @field_validator("ticket_id", mode="before")
    @classmethod
    def ticket_id_must_be_safe(cls, value: object) -> str | None:
        """Reject whitespace and path characters in caller identifiers."""
        try:
            return validate_ticket_id(value)
        except FeedbackValidationError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("text", mode="before")
    @classmethod
    def text_must_not_be_blank(cls, value: object) -> str:
        """Trim text and reject blank or over-long values."""
        if not isinstance(value, str):
            raise ValueError("text must be a string")
        text = value.strip()
        if not text:
            raise ValueError("text must not be blank")
        if len(text) > MAX_TICKET_TEXT_LENGTH:
            raise ValueError(
                f"text must be at most {MAX_TICKET_TEXT_LENGTH} characters"
            )
        return text


class BatchPredictionRequest(BaseModel):
    """A bounded list of tickets to classify in one request."""

    tickets: list[BatchTicket] = Field(
        min_length=1,
        description="Tickets to classify; size is bounded by configuration.",
    )

    @model_validator(mode="after")
    def batch_must_be_unique_and_bounded(self) -> "BatchPredictionRequest":
        """Reject oversized batches and duplicate records before inference."""
        if len(self.tickets) > config.MAX_BATCH_SIZE:
            raise ValueError(
                "tickets must contain at most "
                f"{config.MAX_BATCH_SIZE} records per request"
            )

        supplied_ids = [
            ticket.ticket_id
            for ticket in self.tickets
            if ticket.ticket_id is not None
        ]
        if len(supplied_ids) != len(set(supplied_ids)):
            raise ValueError("ticket_id values must be unique within a batch")

        normalized_texts = [normalize_text(ticket.text) for ticket in self.tickets]
        if len(normalized_texts) != len(set(normalized_texts)):
            raise ValueError("ticket text values must be unique within a batch")
        return self


class BatchPredictionResult(BaseModel):
    """One prediction inside a batch response."""

    index: int = Field(ge=0)
    ticket_id: str | None = None
    predicted_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    class_probabilities: dict[str, float] | None = None
    manual_review: bool
    review_required: bool
    top_features: list[TopFeature]
    queued_for_review: bool


class BatchPredictionResponse(BaseModel):
    """Batch summary and one result per input ticket, in input order."""

    total: int = Field(ge=0)
    review_required_count: int = Field(ge=0)
    queued_for_review_count: int = Field(ge=0)
    results: list[BatchPredictionResult]


class ModelInfoResponse(BaseModel):
    """Public, non-secret information about the active model."""

    model_version: str
    active_version_id: str
    latest_registered_version_id: str
    artifact_path: str
    artifact_exists: bool
    architecture: str
    classes: list[str]
    dataset_version: str
    training_time: str
    metrics_summary: dict[str, Any]
    review_threshold: float = Field(ge=0.0, le=1.0)
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    queue_threshold: float = Field(ge=0.0, le=1.0)
    supported_labels: list[str]
    total_registered_versions: int = Field(ge=0)
    model_metadata_path: str
    application_version: str
    updated_at: str


class RetrainRequest(BaseModel):
    """Optional controlled-retraining action.

    Only ``retrain`` is supported. Retraining creates a new inactive version;
    production activation always requires a separate validated call.
    """

    action: str = Field(default="retrain", max_length=50)

    @field_validator("action", mode="before")
    @classmethod
    def action_must_be_supported(cls, value: object) -> str:
        """Reject unsupported actions with an actionable message."""
        if not isinstance(value, str):
            raise ValueError("action must be a string")
        action = value.strip().lower()
        if action not in SUPPORTED_RETRAINING_ACTIONS:
            supported = ", ".join(sorted(SUPPORTED_RETRAINING_ACTIONS))
            raise ValueError(
                f"Unsupported retraining action {value!r}. "
                f"Supported action(s): {supported}."
            )
        return action


class RetrainResponse(BaseModel):
    """Controlled retraining result with the actual generated report."""

    status: str
    message: str
    activated: bool = False
    new_version_id: str
    active_version_id: str
    report: dict[str, Any]
