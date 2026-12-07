"""FastAPI application for ticket access, preview, and category prediction."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from models.pipeline_predict import (
    PipelineArtifactsNotFound,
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
        "Support ticket access, ML-ready ticket preview, and category "
        "prediction APIs for the VJ Assist AI project. Day 3 uses Naive "
        "Bayes; Day 4 adds a Logistic Regression pipeline."
    ),
    version="0.4.0",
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
    response_model=PredictionResponse,
    summary="Predict a ticket category (Day 4 Logistic Regression)",
)
def predict_ticket_logistic(request: PredictionRequest) -> PredictionResponse:
    """Return the Day 4 pipeline's category prediction and probabilities."""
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

    return PredictionResponse(**result)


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
