"""FastAPI application for tickets, prediction, feedback, and analysis."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

import config
import model_registry
import retraining
import review_queue
from analysis.validation_analysis import (
    ValidationAnalysisError,
    analyze_validation,
)
from dashboard import render_dashboard
from feedback_log import (
    FeedbackStorageError,
    FeedbackValidationError,
    append_feedback,
    canonical_label,
    read_recent_feedback,
)
from models.pipeline_predict import (
    PipelineArtifactsNotFound,
    clear_pipeline_cache,
    predict_ticket_category_pipeline,
)
from models.predict import ModelArtifactsNotFound, predict_ticket_category

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "tickets.csv"
PREVIEW_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "processed_tickets.csv"
)

REQUIRED_COLUMNS = [
    "ticket_id",
    "customer_name",
    "product",
    "issue_text",
    "priority",
    "category",
    "status",
    "created_at",
]

ALLOWED_PRIORITIES = frozenset({"low", "medium", "high", "critical"})
ALLOWED_CATEGORIES = frozenset(
    {
        "authentication",
        "performance",
        "billing",
        "integration",
        "deployment",
        "data",
        "permissions",
        "notifications",
        "ui",
    }
)
ALLOWED_STATUSES = frozenset({"open", "in_progress", "pending", "resolved"})

PREVIEW_LIMIT = 10
PREVIEW_COLUMNS = [
    "ticket_id",
    "subject",
    "description",
    "priority",
    "channel",
    "category",
    "model_text",
    "text_length",
    "word_count",
    "has_urgent_words",
]


class SupportTicket(BaseModel):
    """A single support ticket returned by the API."""

    ticket_id: str = Field(min_length=1)
    customer_name: str = Field(min_length=1)
    product: str = Field(min_length=1)
    issue_text: str = Field(min_length=1)
    priority: str
    category: str
    status: str
    created_at: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    message: str
    total_tickets: int


class PreviewTicket(BaseModel):
    """A cleaned, ML-ready ticket returned by the Day 2 preview API."""

    ticket_id: str = Field(min_length=1)
    subject: str
    description: str
    priority: str = Field(min_length=1)
    channel: str = Field(min_length=1)
    category: str = Field(min_length=1)
    model_text: str = Field(min_length=1)
    text_length: int = Field(ge=0)
    word_count: int = Field(ge=0)
    has_urgent_words: bool


class PredictionRequest(BaseModel):
    """A new ticket message to classify."""

    text: str = Field(min_length=1, description="Ticket text to classify.")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only messages before inference."""
        if not value.strip():
            raise ValueError("text must not be blank")
        return value.strip()


class PredictionResponse(BaseModel):
    """Predicted broad category and confidence-like scores."""

    predicted_category: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    class_probabilities: dict[str, float] | None = None

    @field_validator("class_probabilities")
    @classmethod
    def probabilities_must_be_valid(
        cls, value: dict[str, float] | None
    ) -> dict[str, float] | None:
        """Ensure every probability is in range and distributed over classes."""
        if value is None:
            return value
        for label, score in value.items():
            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Probability for class {label!r} must be between 0 and 1."
                )
        if abs(sum(value.values()) - 1.0) > 1e-6:
            raise ValueError("Class probabilities must sum to 1.")
        return value


class TopFeature(BaseModel):
    """One TF-IDF token that contributed positively to the predicted class."""

    token: str = Field(min_length=1)
    importance: float = Field(gt=0.0)


class LogisticPredictionResponse(PredictionResponse):
    """Day 4 prediction plus the Day 5 explanation and review flag."""

    manual_review: bool
    review_required: bool
    top_features: list[TopFeature]


class FeedbackRequest(BaseModel):
    """A reviewer's feedback for one prediction."""

    ticket_text: str = Field(min_length=1, max_length=5000)
    predicted_label: str = Field(min_length=1, max_length=50)
    confidence: float = Field(ge=0.0, le=1.0)
    corrected_label: str | None = Field(default=None, max_length=50)
    reviewer_notes: str | None = Field(default=None, max_length=2000)

    @field_validator("ticket_text", mode="before")
    @classmethod
    def ticket_text_must_not_be_blank(cls, value: object) -> str:
        """Trim the ticket text and reject whitespace-only values."""
        if not isinstance(value, str):
            raise ValueError("ticket_text must be a string")
        text = value.strip()
        if not text:
            raise ValueError("ticket_text must not be blank")
        return text

    @field_validator("confidence", mode="before")
    @classmethod
    def confidence_must_be_finite(cls, value: object) -> float:
        """Reject booleans, NaN, infinity, and non-numeric values."""
        if isinstance(value, bool):
            raise ValueError("confidence must be a finite number between 0 and 1")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "confidence must be a finite number between 0 and 1"
            ) from exc
        if not math.isfinite(number):
            raise ValueError("confidence must be a finite number between 0 and 1")
        return number

    @field_validator("predicted_label", mode="before")
    @classmethod
    def predicted_label_must_be_supported(cls, value: object) -> str:
        """Normalize the model label to its canonical spelling."""
        return canonical_label(value)

    @field_validator("corrected_label", mode="before")
    @classmethod
    def corrected_label_must_be_supported(cls, value: object) -> str | None:
        """Allow no correction, or a supported canonical category."""
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return canonical_label(value)

    @field_validator("reviewer_notes", mode="before")
    @classmethod
    def reviewer_notes_must_be_optional_text(
        cls, value: object
    ) -> str | None:
        """Trim notes and convert blanks to None."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("reviewer_notes must be a string or null")
        text = value.strip()
        return text or None


class FeedbackRecord(BaseModel):
    """One persisted feedback record."""

    ticket_text: str
    predicted_label: str
    confidence: float
    corrected_label: str | None
    reviewer_notes: str | None
    timestamp: str


class FeedbackResponse(BaseModel):
    """Successful feedback logging response."""

    status: str
    message: str
    record: FeedbackRecord


class ClassAccuracy(BaseModel):
    """Validation accuracy for one category."""

    total: int
    correct: int
    accuracy: float | None


class MisclassificationPair(BaseModel):
    """One actual-to-predicted mistake and its count."""

    actual: str
    predicted: str
    count: int


class LowConfidenceExample(BaseModel):
    """One validation row below the review threshold."""

    text: str
    actual_label: str
    predicted_label: str
    confidence: float
    correct: bool


class AnalysisSummaryResponse(BaseModel):
    """Actual held-out validation results returned by GET /analysis/summary."""

    total_validation_samples: int
    correct_predictions: int
    incorrect_predictions: int
    overall_accuracy: float | None
    class_wise_accuracy: dict[str, ClassAccuracy]
    common_misclassification_pairs: list[MisclassificationPair]
    low_confidence_count: int
    low_confidence_examples: list[LowConfidenceExample]
    review_threshold: float
    validation_source: str
    model: str


class ReviewQueueRecord(BaseModel):
    """One human-in-the-loop review queue record."""

    ticket_id: str
    text: str
    predicted_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    source: str
    suggested_label: str | None = None
    status: str
    reviewer: str | None = None
    review_comment: str | None = None
    created_at: str
    reviewed_at: str | None = None


class ReviewActionRequest(BaseModel):
    """Reviewer decision for one queued ticket."""

    reviewer: str = Field(min_length=1, max_length=100)
    review_comment: str | None = Field(default=None, max_length=2000)
    corrected_label: str | None = Field(default=None, max_length=50)

    @field_validator("reviewer", mode="before")
    @classmethod
    def reviewer_must_not_be_blank(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("reviewer must be a string")
        text = value.strip()
        if not text:
            raise ValueError("reviewer must not be blank")
        return text

    @field_validator("review_comment", mode="before")
    @classmethod
    def review_comment_must_be_optional_text(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("review_comment must be a string or null")
        return value.strip() or None

    @field_validator("corrected_label", mode="before")
    @classmethod
    def corrected_label_must_be_supported(cls, value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return canonical_label(value)


class ReviewActionResponse(BaseModel):
    """Successful reviewer action response."""

    status: str
    message: str
    record: ReviewQueueRecord


class ReviewFlagRequest(BaseModel):
    """A user-flagged misclassification."""

    text: str = Field(min_length=1, max_length=5000)
    predicted_category: str = Field(min_length=1, max_length=50)
    confidence: float = Field(ge=0.0, le=1.0)
    corrected_label: str | None = Field(default=None, max_length=50)
    reviewer: str | None = Field(default=None, max_length=100)
    review_comment: str | None = Field(default=None, max_length=2000)
    ticket_id: str | None = Field(default=None, max_length=100)

    @field_validator("text", mode="before")
    @classmethod
    def text_must_not_be_blank(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("text must be a string")
        text = value.strip()
        if not text:
            raise ValueError("text must not be blank")
        return text

    @field_validator("predicted_category", mode="before")
    @classmethod
    def predicted_category_must_be_supported(cls, value: object) -> str:
        return canonical_label(value)

    @field_validator("corrected_label", mode="before")
    @classmethod
    def corrected_label_must_be_supported(cls, value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return canonical_label(value)

    @field_validator("reviewer", "review_comment", "ticket_id", mode="before")
    @classmethod
    def optional_fields_must_be_text(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("field must be a string or null")
        return value.strip() or None


class ReviewFlagResponse(BaseModel):
    """Result of adding a user flag to the queue."""

    status: str
    message: str
    created: bool
    record: ReviewQueueRecord


class FeedbackImportResponse(BaseModel):
    """Summary of a Day 5 feedback import."""

    imported: int
    skipped_duplicates: int
    skipped_not_disputed: int
    total_queue_records: int


class ModelVersionResponse(BaseModel):
    """One registered model version."""

    version_id: str
    training_time: str
    dataset_version: str
    metrics_summary: dict[str, Any]
    artifact_path: str
    active: bool


class ModelVersionsResponse(BaseModel):
    """Registry listing with the active version identified."""

    active_version_id: str | None
    versions: list[ModelVersionResponse]


class ModelActivationResponse(BaseModel):
    """Successful model activation response."""

    status: str
    message: str
    active_version_id: str
    version: ModelVersionResponse


class ProcessedDataError(ValueError):
    """Raised when the processed CSV cannot be read or decoded safely."""


def _fail(message: str) -> None:
    """Raise an actionable startup error for an invalid dataset."""
    raise RuntimeError(f"Invalid ticket dataset at {DATA_PATH}: {message}")


def load_tickets(path: Path = DATA_PATH) -> list[SupportTicket]:
    """Load and validate the ticket CSV once at application initialization."""
    if not path.is_file():
        _fail("file not found")

    dataframe = pd.read_csv(path, dtype=str, keep_default_na=False)

    if list(dataframe.columns) != REQUIRED_COLUMNS:
        _fail(
            "expected columns "
            f"{REQUIRED_COLUMNS}, found {list(dataframe.columns)}"
        )

    if dataframe.empty:
        _fail("no ticket records found")

    for column in REQUIRED_COLUMNS:
        values = dataframe[column]
        blank_mask = values.isna() | (values.str.strip() == "")
        blank_rows = dataframe.index[blank_mask].tolist()
        if blank_rows:
            csv_rows = ", ".join(str(index + 2) for index in blank_rows)
            _fail(f"column '{column}' is blank in CSV row(s) {csv_rows}")

    duplicate_ids = dataframe.loc[
        dataframe["ticket_id"].duplicated(keep=False), "ticket_id"
    ].unique()
    if len(duplicate_ids) > 0:
        _fail(f"duplicate ticket_id values: {sorted(duplicate_ids)}")

    invalid_priorities = sorted(set(dataframe["priority"]) - ALLOWED_PRIORITIES)
    if invalid_priorities:
        _fail(f"invalid priority values: {invalid_priorities}")

    invalid_categories = sorted(set(dataframe["category"]) - ALLOWED_CATEGORIES)
    if invalid_categories:
        _fail(f"invalid category values: {invalid_categories}")

    invalid_statuses = sorted(set(dataframe["status"]) - ALLOWED_STATUSES)
    if invalid_statuses:
        _fail(f"invalid status values: {invalid_statuses}")

    for row in dataframe.to_dict(orient="records"):
        try:
            datetime.fromisoformat(row["created_at"])
        except ValueError:
            _fail(f"created_at is not ISO 8601: {row['created_at']!r}")

    return [
        SupportTicket(**{key: str(value) for key, value in row.items()})
        for row in dataframe.to_dict(orient="records")
    ]


def _as_text(value: object) -> str:
    """Convert a scalar to text without leaking NaN or None into JSON."""
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _as_bool(value: object) -> bool:
    """Decode boolean CSV values into actual Python booleans."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ProcessedDataError(
        f"has_urgent_words must be a boolean, found {value!r}"
    )


def _as_int(value: object, field: str) -> int:
    """Decode integer CSV values into actual Python integers."""
    if isinstance(value, bool) or value is None:
        raise ProcessedDataError(f"{field} must be an integer, found {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ProcessedDataError(
            f"{field} must be an integer, found {value!r}"
        ) from exc


def load_preview_records(path: Path | None = None) -> list[PreviewTicket]:
    """Read at most ten processed records, without running preprocessing."""
    resolved_path = PREVIEW_DATA_PATH if path is None else Path(path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Processed ticket file not found: {resolved_path}")

    try:
        dataframe = pd.read_csv(resolved_path, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ProcessedDataError(
            f"Processed ticket file is empty (no header): {resolved_path}"
        ) from exc
    except (pd.errors.ParserError, OSError, UnicodeDecodeError) as exc:
        raise ProcessedDataError(
            f"Could not read processed ticket file {resolved_path}: {exc}"
        ) from exc

    missing = [
        column for column in PREVIEW_COLUMNS if column not in dataframe.columns
    ]
    if missing:
        raise ProcessedDataError(
            f"Processed ticket file {resolved_path} is missing columns: "
            f"{', '.join(missing)}"
        )

    records: list[PreviewTicket] = []
    for row in dataframe.head(PREVIEW_LIMIT).to_dict(orient="records"):
        try:
            records.append(
                PreviewTicket(
                    ticket_id=_as_text(row["ticket_id"]),
                    subject=_as_text(row["subject"]),
                    description=_as_text(row["description"]),
                    priority=_as_text(row["priority"]),
                    channel=_as_text(row["channel"]),
                    category=_as_text(row["category"]),
                    model_text=_as_text(row["model_text"]),
                    text_length=_as_int(row["text_length"], "text_length"),
                    word_count=_as_int(row["word_count"], "word_count"),
                    has_urgent_words=_as_bool(row["has_urgent_words"]),
                )
            )
        except (TypeError, ValueError) as exc:
            raise ProcessedDataError(
                f"Processed ticket file {resolved_path} contains invalid data: {exc}"
            ) from exc

    return records


TICKETS = load_tickets()
TICKETS_BY_ID = {ticket.ticket_id: ticket for ticket in TICKETS}

app = FastAPI(
    title="VJ Assist AI API",
    description=(
        "Support ticket access, ML-ready ticket preview, category prediction, "
        "explainable inference, reviewer feedback, validation analysis, a "
        "human review queue, model versioning, and controlled retraining "
        "APIs for the VJ Assist AI project. Day 3 uses Naive Bayes; Day 4 adds "
        "a Logistic Regression pipeline; Day 5 adds local explanations and an "
        "error-analysis dashboard; Day 6 adds reviewer decisions and safe "
        "model version activation."
    ),
    version="0.6.0",
)


@app.get("/health", response_model=HealthResponse, summary="Check API health")
def health() -> HealthResponse:
    """Report API availability and the number of loaded tickets."""
    return HealthResponse(
        status="success",
        message="VJ Assist AI API is running",
        total_tickets=len(TICKETS),
    )


@app.get("/tickets", response_model=list[SupportTicket], summary="List all tickets")
def list_tickets() -> list[SupportTicket]:
    """Return every support ticket in the dataset."""
    return TICKETS


@app.get(
    "/tickets/preview",
    response_model=list[PreviewTicket],
    summary="Preview processed tickets",
)
@app.get(
    "/t/preview",
    response_model=list[PreviewTicket],
    summary="Preview processed tickets (alias)",
)
def preview_tickets() -> list[PreviewTicket]:
    """Return up to ten records from the Day 2 processed ticket CSV."""
    try:
        return load_preview_records()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Processed ticket data not found. Run preprocess.py first. {exc}",
        ) from exc
    except ProcessedDataError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Processed ticket data is unavailable: {exc}",
        ) from exc


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict a ticket category (Day 3 Naive Bayes)",
)
def predict_ticket(request: PredictionRequest) -> PredictionResponse:
    """Return the model's broad category prediction for new ticket text."""
    try:
        result = predict_ticket_category(request.text)
    except ModelArtifactsNotFound as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Prediction model is not available. {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an unexpected error.",
        ) from exc

    return PredictionResponse(**result)


@app.post(
    "/predict/logistic",
    response_model=LogisticPredictionResponse,
    summary="Predict a ticket category (Day 4 Logistic Regression)",
)
def predict_ticket_logistic(
    request: PredictionRequest,
) -> LogisticPredictionResponse:
    """Return the prediction, probabilities, explanation, and review flag."""
    try:
        result = predict_ticket_category_pipeline(request.text)
    except PipelineArtifactsNotFound as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Logistic Regression model is not available. {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an unexpected error.",
        ) from exc

    # Day 6: capture low-confidence predictions without changing the Day 4/5
    # response contract. Queue storage problems must not hide a prediction.
    try:
        queue_threshold = config.validate_queue_threshold(
            config.REVIEW_QUEUE_THRESHOLD
        )
        if float(result["confidence"]) < queue_threshold:
            review_queue.enqueue_prediction(
                text=request.text,
                predicted_category=str(result["predicted_category"]),
                confidence=float(result["confidence"]),
                source="low_confidence_prediction",
            )
    except (review_queue.ReviewQueueError, ValueError, TypeError):
        pass

    return LogisticPredictionResponse(**result)


@app.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=201,
    summary="Log reviewer feedback for a prediction",
)
def submit_feedback(request: FeedbackRequest) -> FeedbackResponse:
    """Append validated reviewer feedback to the local append-only log."""
    try:
        record = append_feedback(
            ticket_text=request.ticket_text,
            predicted_label=request.predicted_label,
            confidence=request.confidence,
            corrected_label=request.corrected_label,
            reviewer_notes=request.reviewer_notes,
        )
    except FeedbackValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FeedbackStorageError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Feedback could not be saved because local storage is "
                "unavailable."
            ),
        ) from exc

    # Day 6: corrected/disputed Day 5 feedback is mirrored into the review
    # queue as pending. It is never approved automatically.
    try:
        review_queue.enqueue_feedback_record(record)
    except (review_queue.ReviewQueueError, ValueError):
        pass

    return FeedbackResponse(
        status="success",
        message="Feedback logged successfully.",
        record=FeedbackRecord(**record),
    )


@app.get(
    "/analysis/summary",
    response_model=AnalysisSummaryResponse,
    summary="Summarize held-out validation performance",
)
def analysis_summary() -> AnalysisSummaryResponse:
    """Return actual held-out metrics, mistakes, and low-confidence cases."""
    try:
        return AnalysisSummaryResponse(**analyze_validation())
    except ValidationAnalysisError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Validation analysis is unavailable. {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Validation analysis failed due to an unexpected error.",
        ) from exc


@app.get(
    "/dashboard",
    response_class=HTMLResponse,
    summary="View the error analysis dashboard",
)
def dashboard() -> HTMLResponse:
    """Render validation analysis and recent feedback as escaped HTML."""
    summary: dict[str, object] | None = None
    analysis_error: str | None = None
    try:
        summary = analyze_validation()
    except ValidationAnalysisError as exc:
        analysis_error = str(exc)
    except Exception:
        analysis_error = (
            "Validation analysis failed due to an unexpected error."
        )

    feedback_records: list[dict[str, object]] = []
    feedback_error: str | None = None
    try:
        feedback_records = read_recent_feedback()
    except FeedbackStorageError as exc:
        feedback_error = str(exc)
    except Exception:
        feedback_error = (
            "Reviewer feedback could not be read due to an unexpected error."
        )

    content = render_dashboard(
        summary=summary,
        feedback=feedback_records,
        analysis_error=analysis_error,
        feedback_error=feedback_error,
    )
    return HTMLResponse(
        content=content,
        headers={"Cache-Control": "no-store"},
    )


@app.get(
    "/tickets/{ticket_id}",
    response_model=SupportTicket,
    summary="Get one ticket by ID",
)
def get_ticket(ticket_id: str) -> SupportTicket:
    """Return the ticket with the exact, case-sensitive ID supplied."""
    ticket = TICKETS_BY_ID.get(ticket_id)
    if ticket is None:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket '{ticket_id}' not found",
        )
    return ticket


def _review_action(
    ticket_id: str,
    action: str,
    request: ReviewActionRequest,
) -> ReviewActionResponse:
    """Apply one reviewer action and translate queue errors to HTTP errors."""
    try:
        record = review_queue.apply_action(
            ticket_id=ticket_id,
            action=action,
            reviewer=request.reviewer,
            review_comment=request.review_comment,
            corrected_label=request.corrected_label,
        )
    except review_queue.ReviewQueueNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except review_queue.ReviewQueueStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except review_queue.ReviewQueueValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except review_queue.ReviewQueueError as exc:
        raise HTTPException(
            status_code=500,
            detail="The review queue could not be updated.",
        ) from exc

    final_status = {
        "approve": "approved",
        "reject": "rejected",
        "defer": "deferred",
    }[action]
    return ReviewActionResponse(
        status="success",
        message=f"Review record {final_status}.",
        record=ReviewQueueRecord(**record),
    )


@app.get(
    "/review-queue",
    response_model=list[ReviewQueueRecord],
    summary="List the human review queue",
)
def list_review_queue(status: str | None = None) -> list[ReviewQueueRecord]:
    """Return all queue records, optionally filtered by review status."""
    normalized_status: str | None = None
    if status is not None:
        normalized_status = status.strip().lower()
        if normalized_status not in review_queue.ALLOWED_STATUSES:
            raise HTTPException(
                status_code=422,
                detail=(
                    "status must be one of: "
                    + ", ".join(review_queue.ALLOWED_STATUSES)
                ),
            )

    try:
        records = review_queue.load_queue()
    except review_queue.ReviewQueueError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Review queue is unavailable. {exc}",
        ) from exc

    if normalized_status is not None:
        records = [
            record
            for record in records
            if record["status"] == normalized_status
        ]
    return [ReviewQueueRecord(**record) for record in records]


@app.post(
    "/review-queue/flag",
    response_model=ReviewFlagResponse,
    status_code=201,
    summary="Flag a misclassified ticket for review",
)
def flag_review_record(request: ReviewFlagRequest) -> ReviewFlagResponse:
    """Add a user-flagged misclassification as a pending queue record."""
    try:
        record, created = review_queue.enqueue_user_flag(
            text=request.text,
            predicted_category=request.predicted_category,
            confidence=request.confidence,
            corrected_label=request.corrected_label,
            reviewer=request.reviewer,
            review_comment=request.review_comment,
            ticket_id=request.ticket_id,
        )
    except review_queue.ReviewQueueValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except review_queue.ReviewQueueError as exc:
        raise HTTPException(
            status_code=500,
            detail="The review queue could not be saved.",
        ) from exc

    return ReviewFlagResponse(
        status="success",
        message=(
            "Ticket added to the review queue."
            if created
            else "Ticket was already in the review queue."
        ),
        created=created,
        record=ReviewQueueRecord(**record),
    )


@app.post(
    "/review-queue/import-feedback",
    response_model=FeedbackImportResponse,
    summary="Import disputed Day 5 feedback into the queue",
)
def import_day5_feedback() -> FeedbackImportResponse:
    """Import corrected/disputed feedback as pending records."""
    try:
        summary = review_queue.import_feedback()
    except FeedbackStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Day 5 feedback could not be read. {exc}",
        ) from exc
    except review_queue.ReviewQueueValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except review_queue.ReviewQueueError as exc:
        raise HTTPException(
            status_code=500,
            detail="The review queue could not be updated.",
        ) from exc
    return FeedbackImportResponse(**summary)


@app.post(
    "/review-queue/{ticket_id}/approve",
    response_model=ReviewActionResponse,
    summary="Approve a queued ticket",
)
def approve_review_record(
    ticket_id: str,
    request: ReviewActionRequest,
) -> ReviewActionResponse:
    """Approve a pending/deferred record with reviewer details."""
    return _review_action(ticket_id, "approve", request)


@app.post(
    "/review-queue/{ticket_id}/reject",
    response_model=ReviewActionResponse,
    summary="Reject a queued ticket",
)
def reject_review_record(
    ticket_id: str,
    request: ReviewActionRequest,
) -> ReviewActionResponse:
    """Reject a pending/deferred record with reviewer details."""
    return _review_action(ticket_id, "reject", request)


@app.post(
    "/review-queue/{ticket_id}/defer",
    response_model=ReviewActionResponse,
    summary="Defer a queued ticket",
)
def defer_review_record(
    ticket_id: str,
    request: ReviewActionRequest,
) -> ReviewActionResponse:
    """Defer a pending record for a later reviewer decision."""
    return _review_action(ticket_id, "defer", request)


@app.get(
    "/models/versions",
    response_model=ModelVersionsResponse,
    summary="List registered model versions",
)
def list_model_versions() -> ModelVersionsResponse:
    """Return every version and identify the currently active one."""
    try:
        registry = model_registry.ensure_initial_model()
    except model_registry.ModelRegistryError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model registry is unavailable. {exc}",
        ) from exc

    return ModelVersionsResponse(
        active_version_id=registry["active_version_id"],
        versions=[
            ModelVersionResponse(**record) for record in registry["versions"]
        ],
    )


@app.post(
    "/models/retrain",
    summary="Run controlled retraining from approved feedback",
)
def retrain_model() -> dict[str, Any]:
    """Retrain from approved corrected feedback and save a new inactive version."""
    try:
        return retraining.run_retraining()
    except (
        retraining.RetrainingError,
        review_queue.ReviewQueueError,
        model_registry.ModelRegistryError,
        ValueError,
        FileNotFoundError,
    ) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Retraining failed due to an unexpected error.",
        ) from exc


@app.post(
    "/models/activate/{version_id}",
    response_model=ModelActivationResponse,
    summary="Validate and activate a model version",
)
def activate_model_version(version_id: str) -> ModelActivationResponse:
    """Activate a registered artifact and make new predictions use it."""
    try:
        record = model_registry.activate_version(version_id)
    except model_registry.ModelVersionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except model_registry.ModelArtifactError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except model_registry.ModelRegistryError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Model activation failed. {exc}",
        ) from exc

    clear_pipeline_cache()
    return ModelActivationResponse(
        status="success",
        message=f"Model version {version_id} is now active.",
        active_version_id=version_id,
        version=ModelVersionResponse(**record),
    )
